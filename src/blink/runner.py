"""Causal frame processing, benchmark clocks and reproducible run artifacts."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import platform
import subprocess
import sys
import time
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from statistics import mean

import cv2
import numpy as np

from .artifacts import InputSnapshot, atomic_json, file_hashes, reserve_directory, start_receipt
from .data import discover_sequences
from .detectors import DetectorTiming, TorchvisionDetector
from .energy import EnergyMeter, cuda_device_uuid, summarize_energy
from .instrumentation import bind_stage
from .evaluation import aggregate_evaluations, evaluate_sequence
from .policies import Policy, novelty_score
from .tracking import SceneTracker
from .types import Detection, Frame


def _source_identity() -> dict:
    module_root = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for path in sorted([*module_root.glob('*.py'), *module_root.glob('*.html')]):
        if path.is_file():
            digest.update(path.name.encode('utf-8') + b'\0' + hashlib.sha256(path.read_bytes()).digest())
    info = {'source_sha256': digest.hexdigest(), 'git_commit': None, 'git_dirty': None}
    # A non-editable install can be nested inside an unrelated checkout.
    # Only attach its Git revision when Git tracks this exact runner.
    def git(*args):
        # Git comes from the experiment environment. Each argument is supplied by this module.
        return subprocess.check_output(['git', '-C', str(module_root), *args], text=True,  # noqa: S603, S607
                                       stderr=subprocess.DEVNULL).strip()
    try:
        git('ls-files', '--error-unmatch', 'runner.py')
        info['git_commit'] = git('rev-parse', 'HEAD')
        info['git_dirty'] = bool(git('status', '--porcelain', '--untracked-files=normal', '--',
                                     ':(top)src/blink', ':(top)configs', ':(top)requirements',
                                     ':(top)scripts', ':(top)pyproject.toml'))
    except (OSError, subprocess.CalledProcessError):
        pass
    return info


def device_info(detector) -> dict:
    data = {'python': sys.version.split()[0], 'platform': platform.platform(),
            'processor': platform.processor(), 'opencv': cv2.__version__, 'numpy': np.__version__,
            'opencv_threads': cv2.getNumThreads(),
            'detector_name': detector.name, 'device': detector.device,
            'checkpoint_hash': detector.checkpoint_hash,
            'checkpoint_description': detector.weights_description, **_source_identity()}
    if isinstance(detector, TorchvisionDetector):
        torch = detector.torch
        data.update(torch=torch.__version__, torch_threads=torch.get_num_threads(),
                    torch_interop_threads=torch.get_num_interop_threads(),
                    float32_matmul_precision=torch.get_float32_matmul_precision())
        import torchvision
        data['torchvision'] = torchvision.__version__
        if detector.device == 'cuda':
            cuda = detector.torch.cuda
            props = cuda.get_device_properties(cuda.current_device())
            try:
                uuid = cuda_device_uuid(detector)
            except (OSError, RuntimeError, ValueError, AttributeError):
                uuid = None
            data.update(cuda_version=detector.torch.version.cuda, gpu_name=props.name,
                        gpu_uuid=uuid, gpu_driver=None,
                        gpu_compute_capability=f'{props.major}.{props.minor}',
                        gpu_multiprocessors=props.multi_processor_count,
                        gpu_total_memory_bytes=props.total_memory,
                        cudnn_version=torch.backends.cudnn.version(),
                        cudnn_benchmark=torch.backends.cudnn.benchmark,
                        cudnn_deterministic=torch.backends.cudnn.deterministic)
            try:
                output = subprocess.check_output(
                    # Use the system driver utility with a fixed read-only query.
                    ['nvidia-smi', '--query-gpu=uuid,driver_version', '--format=csv,noheader'],  # noqa: S607
                    text=True, stderr=subprocess.DEVNULL, timeout=5)
                rows = list(csv.reader(output.splitlines(), skipinitialspace=True))
                if rows:
                    # Driver version is host-wide. Never assume CUDA ordinal and
                    # physical-board index coincide under CUDA_VISIBLE_DEVICES.
                    data['gpu_driver'] = rows[0][1]
            except (OSError, IndexError, subprocess.SubprocessError):
                pass
    return data


def _quantile(values: list[float], quantile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = (len(ordered) - 1) * quantile
    lo = int(rank)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (rank - lo)


def _export_visdrone(path: Path, preds: dict[int, list[Detection]]) -> None:
    with path.open('x', encoding='utf-8') as handle:
        for index, dets in preds.items():
            for det in dets:
                x, y, w, h = det.box.xywh()
                handle.write(f'{index},-1,{x:.2f},{y:.2f},{w:.2f},{h:.2f},'
                             f'{det.score:.5f},{det.label},-1,-1\n')


def _decode(frame: Frame):
    image = cv2.imread(str(frame.path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f'Cannot decode image {frame.path}')
    return image


def _render_video(path, seq, outputs, timings, fps):
    """Render completed decisions offline. Encoding cannot affect scored frames."""
    first = _decode(seq[0])
    h, w = first.shape[:2]
    # MPEG-4 can silently crop the last row or column at odd dimensions.
    pad_h, pad_w = h % 2, w % 2
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), fps,
                             (w + pad_w, h + pad_h))
    try:
        if not writer.isOpened():
            raise OSError(f'Video writer could not open {path}')
        for frame, row in zip(seq, timings):
            display = first if frame is seq[0] else _decode(frame)
            for det in outputs[frame.index]:
                x1, y1, x2, y2 = (round(v) for v in det.box.xyxy())
                color = (0, 225, 0) if det.source == 'detector' else (0, 165, 255)
                cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)
            cv2.putText(display, f"frame {frame.index} | detect={row['action']} | {row['reason']}",
                        (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            if pad_h or pad_w:
                display = cv2.copyMakeBorder(display, 0, pad_h, 0, pad_w,
                                             cv2.BORDER_CONSTANT, value=(0, 0, 0))
            writer.write(display)
    finally:
        writer.release()


def _journal_frame(data, frame, row, dets, events, csv_stream, csv_writer):
    event = {'sequence': frame.sequence, 'frame_index': frame.index,
             'frame_path': frame.path.relative_to(data).as_posix(), 'timing': row,
             'objects': [{'box': d.box.xyxy(), 'label': d.label, 'score': d.score,
                          'track_id': d.track_id, 'source': d.source} for d in dets]}
    if csv_writer is None:
        csv_writer = csv.DictWriter(csv_stream, fieldnames=list(row))
        csv_writer.writeheader()
    csv_writer.writerow(row)
    events.write(json.dumps(event, separators=(',', ':'), allow_nan=False) + '\n')
    # A killed run retains all completed records. A live reader can follow
    # frames.jsonl without polling the model or mutating pipeline state.
    csv_stream.flush()
    events.flush()
    return csv_writer


def _run_sequence(seq, data, policy, detector, tracker_max_age, fps, paced,
                  origin, events, csv_stream, csv_writer, meter, profiler=None):
    tracker = SceneTracker(max_age=tracker_max_age)
    decode = bind_stage(profiler, 'blink.frame.decode', _decode)
    predict = bind_stage(profiler, 'blink.frame.predict', tracker.predict)
    novelty_fn = bind_stage(profiler, 'blink.frame.novelty', novelty_score)
    decide = bind_stage(profiler, 'blink.frame.gate', policy.decide)
    detect = (detector.profiled_detect(profiler)
              if profiler is not None and isinstance(detector, TorchvisionDetector) else detector.detect)
    detect = bind_stage(profiler, 'blink.frame.detect', detect)
    observe = bind_stage(profiler, 'blink.frame.association', tracker.observe)
    journal = bind_stage(profiler, 'blink.frame.journal', _journal_frame)
    latest_detector_step = 0
    previous = None
    predictions = {}
    timings = []
    meter.start()
    seq_start = time.monotonic()
    for step, frame in enumerate(seq, start=1):
        offset = (frame.index - seq[0].index) / fps
        scheduled = seq_start + offset
        if paced:
            pause = scheduled - time.monotonic()
            if pause > 0:
                time.sleep(pause)
        start = time.monotonic()
        available = scheduled if paced else start
        image = decode(frame)
        if previous is not None and image.shape[:2] != previous.shape[:2]:
            raise ValueError(f'Frame dimensions changed in {frame.sequence} at frame {frame.index}: '
                             f'{previous.shape[:2]} to {image.shape[:2]} (height, width)')
        decode_ms = (time.monotonic() - start) * 1000
        predict_ms = novelty_ms = novelty = association_ms = 0.0
        camera_compensated = False
        propagated = []
        if step > 1 and policy.name != 'full':
            ts = time.monotonic()
            propagated = predict(image)
            predict_ms = (time.monotonic() - ts) * 1000
            if policy.needs_novelty:
                novelty, novelty_ms, camera_compensated = novelty_fn(
                    previous, image, policy.compensate_camera)
        ts = time.monotonic()
        age = step - latest_detector_step
        uncertainty = tracker.uncertainty
        run_detector, reason = decide(step, age, novelty, uncertainty)
        gate_ms = (time.monotonic() - ts) * 1000 + novelty_ms
        measures = DetectorTiming()
        if run_detector:
            ts = time.monotonic()
            dets, measures = detect(image)
            # External clock covers the complete call, including returned Python boxes.
            detect_call_ms = (time.monotonic() - ts) * 1000
            if policy.name != 'full':
                ts = time.monotonic()
                dets = observe(image, dets)
                association_ms = (time.monotonic() - ts) * 1000
            latest_detector_step = step
        else:
            dets, detect_call_ms = propagated, 0.0
        predictions[frame.index] = dets
        finished = time.monotonic()
        latency_ms = (finished - available) * 1000
        previous = image
        row = {'sequence': frame.sequence, 'frame_index': frame.index,
               'source_timestamp_s': (frame.index - 1) / fps, 'clip_timestamp_s': offset,
               'scheduled_arrival_s': scheduled - origin if paced else None,
               'available_at_s': available - origin, 'finished_at_s': finished - origin,
               'action': int(run_detector), 'reason': reason,
               'refresh_age': age, 'novelty_score': round(novelty, 8),
               'uncertainty_score': round(uncertainty, 8),
               'camera_compensated': int(camera_compensated),
               'decode_ms': decode_ms, 'predict_ms': predict_ms, 'gate_ms': gate_ms,
               'association_ms': association_ms, 'preprocess_ms': measures.preprocess_ms,
               'h2d_ms': measures.h2d_ms, 'upload_bytes': measures.upload_bytes,
               'gpu_input_conversion_ms': measures.gpu_input_conversion_ms,
               'detector_cuda_ms': measures.detector_cuda_ms,
               'detector_wall_ms': measures.detector_wall_ms, 'detect_call_ms': detect_call_ms,
               'post_ms': measures.post_ms, 'frame_processing_ms': (finished - start) * 1000,
               'latency_ms': latency_ms, 'deadline_missed': int(paced and latency_ms > 1000 / fps),
               'objects': len(dets), 'power_w': meter.latest_power_w}
        timings.append(row)
        csv_writer = journal(data, frame, row, dets, events, csv_stream, csv_writer)
        if profiler is not None:
            profiler.step()
    active_wall = time.monotonic() - seq_start
    energy = meter.stop(sequence=seq[0].sequence, frames=len(seq))
    return predictions, timings, csv_writer, active_wall, energy


def run_dataset(data: Path, out: Path, detector, policy: Policy,
                limit_sequences: int = 0, limit_frames: int = 0,
                fps: float = 15.0, paced: bool = False, warmup: int = 2,
                save_video: bool = False, *, windows=None, tracker_max_age: int = 16,
                config: dict | None = None, energy_meter=None,
                iou_threshold: float = 0.5, profiler=None) -> dict:
    """Run once. The outer clock includes setup, scoring, export and all artifact writes.

    status.json is the timing receipt, written immediately after the measured
    payload and its checksums. The cost of publishing that receipt is excluded.
    """
    origin = time.monotonic()
    if not math.isfinite(fps) or fps <= 0 or warmup < 0 or tracker_max_age < 1:
        raise ValueError('fps and tracker_max_age must be positive and warmup nonnegative')
    if not math.isfinite(iou_threshold) or not 0 < iou_threshold <= 1:
        raise ValueError('iou_threshold must be in (0, 1]')
    data = Path(data).resolve()
    out = reserve_directory(Path(out))
    receipt = start_receipt(out)
    try:
        sequences = discover_sequences(data, limit_sequences, limit_frames, windows=windows)
        if profiler is not None and len(sequences) != 1:
            raise ValueError('Select exactly one sequence per diagnostic trace')
        actual_windows = [{'sequence': s[0].sequence, 'start': s[0].index, 'end': s[-1].index}
                          for s in sequences]
        env = device_info(detector)
        classes = list(detector.supported_classes)
        model = {'name': detector.name, 'architecture': getattr(detector, 'architecture', None),
                 'precision': getattr(detector, 'precision', None),
                 'upload_dtype': getattr(detector, 'upload_dtype', None),
                 'backbone_mode': getattr(detector, 'backbone_mode', None),
                 'score_threshold': getattr(detector, 'threshold', None),
                 'label_map': getattr(detector, 'label_map', None),
                 'checkpoint_hash': detector.checkpoint_hash,
                 'weights_description': detector.weights_description, 'supported_classes': classes}
        plan = config if config is not None else {}
        scoring = {'classes': classes, 'fps': fps, 'iou_threshold': iou_threshold}
        inputs = InputSnapshot(data, sequences)
        manifest = {**env, 'schema_version': 1, 'run_id': receipt['run_id'], 'environment': env,
                    'profiled': profiler is not None, 'model': model, 'dataset': str(data), 'windows': actual_windows,
                    'input_sha256': inputs.sha256, 'policy': asdict(policy),
                    'supported_classes': classes, 'scoring': scoring, 'fps': fps, 'paced': paced,
                    'warmup': warmup, 'save_video': save_video, 'tracker_max_age': tracker_max_age,
                    'clock': 'time.monotonic', 'origin_monotonic_s': origin, 'config': plan}
        atomic_json(out / 'manifest.json', manifest)
        pred_dir = out / 'predictions_visdrone'
        pred_dir.mkdir()
        warm_start = time.monotonic()
        if warmup:
            detector.warmup(_decode(sequences[0][0]), warmup)
        if hasattr(detector, 'reset_peak_memory'):
            detector.reset_peak_memory()
        warm_wall = time.monotonic() - warm_start
        all_timings, evaluations, intervals = [], [], []
        active_wall = 0.0
        export_wall = scoring_wall = rendering_wall = 0.0
        csv_writer = None
        meter_context = (EnergyMeter.for_detector(detector) if energy_meter is None
                         else nullcontext(energy_meter))
        with meter_context as meter, (out / 'frames.jsonl').open('x', encoding='utf-8') as events, (
                out / 'timings.csv').open('x', encoding='utf-8', newline='') as csv_stream:
            for seq in sequences:
                with profiler.capture() if profiler is not None else nullcontext():
                    preds, rows, csv_writer, seconds, interval = _run_sequence(
                        seq, data, policy, detector, tracker_max_age, fps, paced,
                        origin, events, csv_stream, csv_writer, meter, profiler)
                active_wall += seconds
                intervals.append(interval)
                all_timings.extend(rows)
                seq_name = seq[0].sequence
                ts = time.monotonic()
                _export_visdrone(pred_dir / f'{seq_name}.txt', preds)
                export_wall += time.monotonic() - ts
                ts = time.monotonic()
                evaluation = evaluate_sequence(seq, preds, detector.supported_classes,
                                               threshold=iou_threshold, fps=fps)
                evaluations.append({'sequence': seq_name, **evaluation,
                                    'event_recall_3f': evaluation['events']['event_recall_3f']})
                scoring_wall += time.monotonic() - ts
                if save_video:
                    ts = time.monotonic()
                    _render_video(out / f'{seq_name}_{policy.name}.mp4', seq, preds, rows, fps)
                    rendering_wall += time.monotonic() - ts
        n = len(all_timings)
        refresh = [r for r in all_timings if r['action']]
        def avg(key):
            return mean(r[key] for r in all_timings)

        result = {'run_id': receipt['run_id'], 'run_dir': str(out), 'policy': asdict(policy),
                  'profiled': profiler is not None,
                  'dataset': str(data), 'scoring': scoring, 'frames': n, 'sequences': len(sequences),
                  'detector_calls': len(refresh), 'call_fraction': len(refresh) / n,
                  'boxes': sum(r['objects'] for r in all_timings),
                  'warmup_calls': warmup, 'warmup_wall_s': warm_wall,
                  'active_pipeline_wall_s': active_wall, 'prediction_export_wall_s': export_wall,
                  'scoring_wall_s': scoring_wall, 'rendering_wall_s': rendering_wall,
                  'gpu_detector_ms_per_frame': avg('detector_cuda_ms'),
                  'detect_call_ms_per_frame': avg('detect_call_ms'),
                  'mean_detect_call_ms': mean(r['detect_call_ms'] for r in refresh),
                  'cpu_prediction_gate_ms_per_frame': avg('predict_ms') + avg('gate_ms'),
                  'cpu_tracking_gate_ms_per_frame': avg('predict_ms') + avg('gate_ms') + avg('association_ms'),
                  'mean_frame_processing_ms': avg('frame_processing_ms'),
                  'mean_latency_ms': avg('latency_ms'),
                  'p50_latency_ms': _quantile([r['latency_ms'] for r in all_timings], .50),
                  'p95_latency_ms': _quantile([r['latency_ms'] for r in all_timings], .95),
                  'p95_refresh_frame_ms': _quantile([r['frame_processing_ms'] for r in refresh], .95),
                  'offline_effective_fps': n / active_wall if not paced else None,
                  'paced_input_fps': fps if paced else None,
                  'paced_deadline_miss_fraction': avg('deadline_missed') if paced else None,
                  'peak_gpu_memory_mb': getattr(detector, 'peak_memory_bytes', 0) / 1e6,
                  'energy': summarize_energy(intervals), 'quality': aggregate_evaluations(evaluations),
                  'per_sequence_quality': evaluations, 'environment': env,
                  'limitations': ['CUDA time measures model forward only. CPU and GPU timelines may overlap.',
                                  'Active sequence time includes frame journaling and any pacing waits.',
                                  'Source timestamps assume a declared constant FPS.',
                                  'Scores are class-restricted pilot metrics.']}
        inputs.verify()
        atomic_json(out / 'metrics.json', result)
        hashes = file_hashes(out)
        wall_s = time.monotonic() - origin
        atomic_json(out / 'status.json', {**receipt, 'status': 'complete',
                    'files_sha256': hashes, 'run_dataset_wall_s': wall_s})
        return {**result, 'run_dataset_wall_s': wall_s}
    except BaseException as error:
        # SIGKILL leaves the initial 'running' receipt; consumers reject both states.
        atomic_json(out / 'status.json', {**receipt, 'status': 'failed',
                                          'error_type': type(error).__name__, 'error': str(error)})
        raise
