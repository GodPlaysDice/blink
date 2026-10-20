"""Single-process causal detector/propagator with stage-level timing.

Policy comparisons execute model calls for real; there is NO inference caching
or GT access on the decision path. Evaluator runs only after sequence completion.
"""
from __future__ import annotations
import csv
import json
import os
import platform
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from statistics import mean
import cv2
from .data import discover_sequences
from .detectors import ToyDetector, TorchvisionDetector
from .evaluation import aggregate_evaluations, evaluate_sequence
from .policies import Policy, novelty_score
from .tracking import SceneTracker
from .types import Detection, Frame


def commit_sha() -> str | None:
    try:
        return subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def device_info(detector) -> dict:
    data = {'python': sys.version.split()[0], 'platform': platform.platform(),
            'processor': platform.processor(), 'opencv': cv2.__version__,
            'detector_name': detector.name, 'device': detector.device,
            'checkpoint_hash': detector.checkpoint_hash,
            'checkpoint_description': detector.weights_description,
            'git_commit': commit_sha()}
    if isinstance(detector, TorchvisionDetector):
        data['torch'] = detector.torch.__version__
        import torchvision
        data['torchvision'] = torchvision.__version__
        if detector.device == 'cuda':
            data['cuda_version'] = detector.torch.version.cuda
            data['gpu_name'] = detector.torch.cuda.get_device_name()
    return data


def _dump_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False)
                    + '\n', encoding='utf-8')


def _quantile(values: list[float], quantile: float) -> float:
    if not values:
        return 0.0
    values = sorted(values)
    rank = (len(values) - 1) * quantile
    lo = int(rank)
    hi = min(lo + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (rank - lo)


def _export_visdrone(path: Path, preds: dict[int, list[Detection]]) -> None:
    # Official result files use target_id=-1, truncation=-1, occlusion=-1.
    # For COCO pilot these are 5-class files; NOT official ten-class scores.
    with path.open('w', encoding='utf-8') as handle:
        for i, dets in sorted(preds.items()):
            for det in dets:
                x, y, w, h = det.box.xywh()
                handle.write(f'{i},-1,{x:.2f},{y:.2f},{w:.2f},{h:.2f},'
                             f'{det.score:.5f},{det.label},-1,-1\n')


def run_dataset(data: Path, out: Path, detector, policy: Policy,
                limit_sequences: int = 0, limit_frames: int = 0,
                fps: float = 15.0, paced: bool = False, warmup: int = 2,
                save_video: bool = False) -> dict:
    if fps <= 0:
        raise ValueError('fps must be positive')
    sequences = discover_sequences(data, limit_sequences, limit_frames)
    out.mkdir(parents=True, exist_ok=True)
    predictions_dir = out / 'predictions_visdrone'
    predictions_dir.mkdir(exist_ok=True)
    timings, outputs, evaluations = [], [], []
    processed = 0
    calls = 0
    first_frame = cv2.imread(str(sequences[0][0].path))
    if first_frame is None:
        raise ValueError(f'Cannot decode first frame {sequences[0][0].path}')
    if warmup:
        detector.warmup(first_frame, warmup)
    started = time.perf_counter()
    active_pipeline_wall_s = 0.0
    for seq in sequences:
        tracker = SceneTracker(max_age=max(policy.max_refresh * 2, 16))
        latest_detector_index = 0
        previous = None
        outputs_seq = {}
        writer = None
        if save_video:
            dst_video = out / f'{seq[0].sequence}_{policy.name}.mp4'
            video_first_frame = cv2.imread(str(seq[0].path))
            if video_first_frame is None:
                raise ValueError(f'Unable to decode {seq[0].path}')
            writer = cv2.VideoWriter(str(dst_video), cv2.VideoWriter_fourcc(*'mp4v'),
                                     fps, (video_first_frame.shape[1], video_first_frame.shape[0]))
            if not writer.isOpened():
                raise IOError('cv2.VideoWriter could not initialize; disable --video')
        seq_start = time.perf_counter()
        for frame in seq:
            scheduled_arrival = seq_start + (frame.index - 1) / fps
            if paced:
                pause = scheduled_arrival - time.perf_counter()
                if pause > 0:
                    time.sleep(pause)
            available_at = scheduled_arrival if paced else time.perf_counter()
            start = time.perf_counter()
            image = cv2.imread(str(frame.path), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f'Corrupt image {frame.path}')
            decode_ms = (time.perf_counter() - start) * 1000
            predict_ms = 0.0
            novelty_ms = 0.0
            novelty = 0.0
            camera_compensated = False
            association_ms = 0.0
            propagated = []
            if frame.index > 1 and policy.name != 'full':
                ts = time.perf_counter()
                propagated = tracker.predict(image)
                predict_ms = (time.perf_counter() - ts) * 1000
                if policy.needs_novelty:
                    novelty, novelty_ms, camera_compensated = novelty_score(
                        previous, image, policy.compensate_camera)
            ts = time.perf_counter()
            age = frame.index - latest_detector_index
            decision_uncertainty = tracker.uncertainty
            run_detector, reason = policy.decide(frame.index, age,
                                                  novelty, decision_uncertainty)
            gate_ms = (time.perf_counter() - ts) * 1000 + novelty_ms
            if run_detector:
                dets, measures = detector.detect(image)
                calls += 1
                if policy.name != 'full':
                    association_start = time.perf_counter()
                    dets = tracker.observe(image, dets)
                    association_ms = (time.perf_counter() - association_start) * 1000
                latest_detector_index = frame.index
            else:
                dets = propagated
                from .detectors import DetectorTiming
                measures = DetectorTiming()
            previous = image
            outputs_seq[frame.index] = dets
            outputs.append({'sequence': frame.sequence, 'frame_index': frame.index,
                            'objects': [{'box': d.box.xyxy(), 'label': d.label,
                                         'score': d.score, 'track_id': d.track_id,
                                         'source': d.source} for d in dets]})
            processed += 1
            if writer:
                display = image.copy()
                for d in dets:
                    x1, y1, x2, y2 = (round(a) for a in d.box.xyxy())
                    color = (0, 225, 0) if d.source == 'detector' else (0, 165, 255)
                    cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)
                cv2.putText(display, f'{policy.name} | detect={int(run_detector)} | {reason}',
                            (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
                writer.write(display)
            finished = time.perf_counter()
            elapsed_ms = (finished - available_at) * 1000
            frame_processing_ms = (finished - start) * 1000
            deadline_ms = 1000.0 / fps
            row = {'sequence': frame.sequence, 'frame_index': frame.index,
                   'source_timestamp_s': (frame.index - 1) / fps,
                   'action': int(run_detector), 'reason': reason,
                   'refresh_age': age, 'novelty_score': round(novelty, 8),
                   'uncertainty_score': round(decision_uncertainty, 8),
                   'camera_compensated': int(camera_compensated),
                   'decode_ms': decode_ms, 'predict_ms': predict_ms,
                   'gate_ms': gate_ms, 'association_ms': association_ms,
                   'preprocess_ms': measures.preprocess_ms,
                   'h2d_ms': measures.h2d_ms,
                   'detector_cuda_ms': measures.detector_cuda_ms,
                   'detector_wall_ms': measures.detector_wall_ms,
                   'post_ms': measures.post_ms,
                   'frame_processing_ms': frame_processing_ms,
                   'latency_ms': elapsed_ms,
                   'deadline_missed': int(paced and elapsed_ms > deadline_ms),
                   'objects': len(dets)}
            timings.append(row)
        if writer:
            writer.release()
        _export_visdrone(predictions_dir / f'{seq[0].sequence}.txt', outputs_seq)
        active_pipeline_wall_s += time.perf_counter() - seq_start
        evaluations.append(evaluate_sequence(seq, outputs_seq, detector.supported_classes, fps=fps))
    # Throughput excludes metric evaluation, serialization, and warmup. With --video,
    # visual rendering adds overhead; benchmark runs must disable --video.
    total_wall = active_pipeline_wall_s
    with (out / 'frames.jsonl').open('w', encoding='utf-8') as handle:
        for item in outputs:
            handle.write(json.dumps(item) + '\n')
    with (out / 'timings.csv').open('w', encoding='utf-8', newline='') as handle:
        writer_csv = csv.DictWriter(handle, fieldnames=list(timings[0]))
        writer_csv.writeheader()
        writer_csv.writerows(timings)
    result = {'policy': asdict(policy), 'dataset': str(Path(data).resolve()),
              'frames': processed, 'sequences': len(sequences),
              'detector_calls': calls, 'call_fraction': calls / processed,
              'gpu_detector_ms_per_frame': sum(t['detector_cuda_ms'] for t in timings) / processed,
              'cpu_prediction_gate_ms_per_frame': sum(t['predict_ms'] + t['gate_ms']
                                                       for t in timings) / processed,
              'cpu_tracking_gate_ms_per_frame': sum(t['predict_ms'] + t['gate_ms']
                         + t['association_ms'] for t in timings) / processed,
              'mean_frame_processing_ms': mean(t['frame_processing_ms'] for t in timings),
              'mean_latency_ms': mean(t['latency_ms'] for t in timings),
              'p95_latency_ms': _quantile([t['latency_ms'] for t in timings], .95),
              'p95_refresh_frame_ms': _quantile([t['frame_processing_ms'] for t in timings
                                                if t['action'] == 1], .95),
              'offline_effective_fps': processed / total_wall if not paced else None,
              'paced_input_fps': fps if paced else None,
              'paced_deadline_miss_fraction': (sum(t['deadline_missed'] for t in timings)
                                               / processed) if paced else None,
              'peak_gpu_memory_mb': getattr(detector, 'peak_memory_bytes', 0) / 1e6,
              'quality': aggregate_evaluations(evaluations),
              'per_sequence_quality': [{ 'sequence': s[0].sequence,
                                          'tp': m['tp'], 'fp': m['fp'], 'fn': m['fn'],
                                          'f1': m['f1'], 'event_recall_3f':
                                          m['events']['event_recall_3f']}
                                      for s, m in zip(sequences, evaluations)],
              'limitations': ['Detector GPU time is CUDA forward pass only (not total GPU busy time).',
                              'No video recording during benchmark runs: --video adds overhead.',
                              'Scores are restricted-class pilot metrics, NOT official VisDrone AP.',
                              'CPU + CUDA timelines must be examined separately for overlap.',
                              'Source timestamps use a declared constant FPS, not dataset capture metadata.'],
              'environment': device_info(detector)}
    _dump_json(out / 'metrics.json', result)
    _dump_json(out / 'manifest.json', result['environment'])
    return result
