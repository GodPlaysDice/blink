"""One CLI for reproducible setup verification, datasets and experiments."""
from __future__ import annotations
import argparse
import csv
import json
import platform
import sys
from pathlib import Path
from .data import verify_dataset
from .policies import Policy


def _json(data: dict) -> None:
    print(json.dumps(data, indent=2, sort_keys=True, allow_nan=False))


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog='blink', description='HPML Team 43 research runtime')
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('doctor', help='Report exact environment and CUDA readiness').add_argument(
        '--json', action='store_true', help='machine readable JSON')
    dl = sub.add_parser('download', help='Download and checksum official VisDrone2019-VID split')
    dl.add_argument('--split', choices=['train','val','test-dev'], default='val')
    dl.add_argument('--dir', type=Path, default=Path('data/visdrone'))
    dl.add_argument('--no-extract', action='store_true')
    inspect = sub.add_parser('inspect', help='Validate dataset and output 20 annotated previews')
    inspect.add_argument('--data', type=Path, default=Path('data/visdrone/val'))
    inspect.add_argument('--out', type=Path, default=Path('runs/inspection'))
    inspect.add_argument('--limit-sequences', type=int, default=0)
    inspect.add_argument('--preview-count', type=int, default=20)
    toy = sub.add_parser('synthetic', help='Real end-to-end CPU correctness trial; NOT research evidence')
    toy.add_argument('--out', type=Path, default=Path('runs/synthetic'))
    toy.add_argument('--frames', type=int, default=24)
    toy.add_argument('--size', type=int, default=200)
    toy.add_argument('--policies', default='full,fixed,frame_diff,uncertainty,predictive')
    toy.add_argument('--video', action='store_true')
    for name in ('run','sweep'):
        cmd = sub.add_parser(name, help='Real-data run' if name == 'run'
                             else 'Policy sweep on real VisDrone images')
        cmd.add_argument('--data', type=Path, default=Path('data/visdrone/val'))
        cmd.add_argument('--out', type=Path, default=Path('runs/real'))
        cmd.add_argument('--detector', choices=['torchvision','toy'], default='torchvision')
        cmd.add_argument('--arch', choices=['mobile320','resnet50fpnv2'], default='mobile320')
        cmd.add_argument('--checkpoint', help='Verified 10-class TorchVision checkpoint path')
        cmd.add_argument('--device', choices=['auto','cuda','cpu'], default='auto')
        cmd.add_argument('--precision', choices=['fp32','amp'], default='fp32')
        cmd.add_argument('--score', type=float, default=0.4)
        cmd.add_argument('--limit-sequences', type=int, default=1)
        cmd.add_argument('--limit-frames', type=int, default=30)
        cmd.add_argument('--warmup', type=int, default=2)
        cmd.add_argument('--fps', type=float, default=15.)
        cmd.add_argument('--paced', action='store_true')
        cmd.add_argument('--video', action='store_true')
        cmd.add_argument('--camera-compensation', action='store_true')
        cmd.add_argument('--max-refresh', type=int, default=12)
        cmd.add_argument('--novelty', type=float, default=0.04)
        cmd.add_argument('--uncertainty', type=float, default=0.60)
        cmd.add_argument('--interval', type=int, default=4)
        if name == 'run':
            cmd.add_argument('--policy', choices=['full','fixed','frame_diff',
                                                 'uncertainty','predictive'], default='full')
    analyze = sub.add_parser('analyze', help='Aggregate run summaries into a comparison CSV')
    analyze.add_argument('directories', nargs='+', type=Path)
    analyze.add_argument('--out', type=Path, default=Path('runs/comparison.csv'))
    prof = sub.add_parser('profile', help='Collect separate PyTorch profiler trace (not benchmark)')
    prof.add_argument('--data', type=Path, default=Path('data/visdrone/val'))
    prof.add_argument('--out', type=Path, default=Path('runs/profiler_trace.json'))
    prof.add_argument('--arch', choices=['mobile320','resnet50fpnv2'], default='mobile320')
    prof.add_argument('--device', choices=['auto','cuda','cpu'], default='auto')
    prof.add_argument('--checkpoint')
    return parser


def _make_detector(args):
    from .detectors import ToyDetector, TorchvisionDetector
    if args.detector == 'toy':
        return ToyDetector()
    return TorchvisionDetector(device=args.device, architecture=args.arch,
                               checkpoint=args.checkpoint, score_threshold=args.score,
                               precision=args.precision)


def _doctor():
    import cv2
    import numpy
    data = {'python': sys.version.split()[0], 'platform': platform.platform(),
            'numpy': numpy.__version__, 'opencv': cv2.__version__,
            'cuda_available': False, 'gpu_qualified': False,
            'warning': 'CPU-only synthetic tests do not establish HPML GPU performance.'}
    try:
        import torch
        import torchvision
        data.update(torch=torch.__version__, torchvision=torchvision.__version__,
                    cuda_available=bool(torch.cuda.is_available()),
                    cuda_compiled_version=torch.version.cuda)
        if torch.cuda.is_available():
            data['gpu_name'] = torch.cuda.get_device_name()
            data['gpu_qualified'] = True
            data['warning'] = 'GPU detected. Detector/data/evaluation still require validation.'
    except (ImportError, OSError) as exc:
        data['torch_status'] = str(exc)
    return data


def _inspect(args):
    import cv2
    from .data import discover_sequences, VISDRONE_CLASSES
    seqs = discover_sequences(args.data, limit_sequences=args.limit_sequences)
    report = verify_dataset(args.data, args.limit_sequences)
    args.out.mkdir(parents=True, exist_ok=True)
    # Cover the full selected collection, not only three frames per sequence.
    available = [fr for seq in seqs for fr in seq]
    count = min(max(0, args.preview_count), len(available))
    picks = ([0] if count == 1 else
             [round(i * (len(available) - 1) / (count - 1)) for i in range(count)])
    previews = 0
    for index in picks:
        fr = available[index]
        img = cv2.imread(str(fr.path))
        if img is None:
            raise ValueError(f'Unable to read {fr.path}')
        for ann in fr.annotations:
            box = ann.detection.box
            color = (0, 255, 0) if ann.detection.label in VISDRONE_CLASSES else (0, 128, 128)
            cv2.rectangle(img, (int(box.x1), int(box.y1)),
                          (int(box.x2), int(box.y2)), color, 1)
        filename = args.out / f'{fr.sequence}_{fr.index:07d}.jpg'
        if not cv2.imwrite(str(filename), img):
            raise IOError(f'Failed to write annotated preview {filename}')
        previews += 1
    report['previews_written'] = previews
    (args.out / 'dataset_report.json').write_text(json.dumps(report, indent=2)+'\n')
    return report


def _synthetic(args):
    from .synthetic import generate
    from .runner import run_dataset
    from .detectors import ToyDetector
    root = generate(args.out / 'toy_data', args.frames, args.size)
    policies = [p.strip() for p in args.policies.split(',') if p.strip()]
    results = {}
    for name in policies:
        cfg = Policy(name=name, interval=4, novelty_threshold=0.02,
                     uncertainty_threshold=0.5, max_refresh=7)
        results[name] = run_dataset(root, args.out / name, ToyDetector(), cfg,
                                    warmup=0, fps=15, save_video=args.video)
    summary = {'fixture': 'generated images + labels; CPU pixel detector (NO GPU)',
               'research_benchmark_valid': False,
               'policies': results}
    (args.out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    return {'research_benchmark_valid': False, 'frames': args.frames,
            'policies': {k: {'calls': v['detector_calls'],
                             'f1': v['quality']['f1'],
                             'event_recall_3f': v['quality']['events']['event_recall_3f']}
                         for k, v in results.items()},
            'artifacts': str(args.out.resolve())}


def _run(args):
    from .runner import run_dataset
    if args.detector == 'toy':
        print('WARNING: toy detector is an RGB unit-test tool, not an aerial object detector.',
              file=sys.stderr)
    detector = _make_detector(args)
    cfg = Policy(args.policy, args.interval, args.novelty, args.uncertainty,
                 args.max_refresh, args.camera_compensation)
    return run_dataset(args.data, args.out / args.policy, detector, cfg,
                       args.limit_sequences, args.limit_frames,
                       args.fps, args.paced, args.warmup, args.video)


def _sweep(args):
    from .runner import run_dataset
    detector = _make_detector(args)
    configs = [Policy('full'),
               *[Policy('fixed', interval=k) for k in (2,4,8,16)],
               *[Policy('frame_diff', novelty_threshold=t,
                        max_refresh=args.max_refresh,
                        compensate_camera=args.camera_compensation) for t in (.02, .04, .08)],
               *[Policy('uncertainty', uncertainty_threshold=t,
                        max_refresh=args.max_refresh) for t in (.25,.60,1.)],
               *[Policy('predictive', novelty_threshold=t,
                        uncertainty_threshold=args.uncertainty,
                        max_refresh=args.max_refresh,
                        compensate_camera=args.camera_compensation) for t in (.02,.04,.08)]]
    results = []
    for i, cfg in enumerate(configs):
        path = args.out / f'{i:02d}_{cfg.name}'
        result = run_dataset(args.data, path, detector, cfg,
                             args.limit_sequences, args.limit_frames,
                             args.fps, args.paced, args.warmup, args.video)
        results.append((path, result))
    _analyze_paths([x[0] for x in results], args.out / 'comparison.csv')
    return {'runs': len(results), 'comparison_csv': str(args.out / 'comparison.csv'),
            'message': 'Match detector-call/GPU-time budgets during scientific analysis. '
                       'These sweeps are descriptive, not budget-matched proof.'}


def _analyze_paths(paths, out):
    rows = []
    for directory in paths:
        p = Path(directory) / 'metrics.json'
        if not p.exists():
            raise FileNotFoundError(f'Missing metrics.json: {p}')
        m = json.loads(p.read_text())
        rows.append({'run': str(directory), 'policy': m['policy']['name'],
                     'interval': m['policy']['interval'],
                     'novelty_threshold': m['policy']['novelty_threshold'],
                     'uncertainty_threshold': m['policy']['uncertainty_threshold'],
                     'max_refresh': m['policy']['max_refresh'],
                     'frames': m['frames'], 'calls_fraction': m['call_fraction'],
                     'gpu_detector_ms_per_frame': m['gpu_detector_ms_per_frame'],
                     'cpu_prediction_gate_ms_per_frame': m['cpu_prediction_gate_ms_per_frame'],
                     'cpu_tracking_gate_ms_per_frame': m['cpu_tracking_gate_ms_per_frame'],
                     'offline_effective_fps': m['offline_effective_fps'],
                     'peak_gpu_memory_mb': m['peak_gpu_memory_mb'],
                     'mean_latency_ms': m['mean_latency_ms'],
                     'p95_latency_ms': m['p95_latency_ms'],
                     'gt_precision_pilot': m['quality']['precision'],
                     'gt_recall_pilot': m['quality']['recall'],
                     'event_recall_3f': m['quality']['events']['event_recall_3f'],
                     'never_detected': m['quality']['events']['never_detected'],
                     'detector_name': m['environment']['detector_name'],
                     'checkpoint_hash': m['environment']['checkpoint_hash']})
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return {'saved': str(out), 'rows': len(rows),
            'warning': 'Pilot IoU scores are NOT VisDrone official mAP; '
                       'comparison rows are not automatically matched by compute budget.'}


def _profile(args):
    import cv2
    import torch
    from .data import discover_sequences
    from .detectors import TorchvisionDetector
    seq = discover_sequences(args.data, limit_sequences=1, limit_frames=1)[0]
    im = cv2.imread(str(seq[0].path))
    detector = TorchvisionDetector(device=args.device, architecture=args.arch,
                                   checkpoint=args.checkpoint)
    detector.warmup(im, repetitions=2)
    activities = [torch.profiler.ProfilerActivity.CPU]
    if detector.device == 'cuda':
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with torch.profiler.profile(activities=activities, record_shapes=True,
                                profile_memory=True) as prof:
        detector.detect(im)
    prof.export_chrome_trace(str(args.out))
    return {'trace': str(args.out), 'warning': 'Profiler trace is diagnostic only; '
                       'use unprofiled `blink run` for headline performance.'}


def main(argv: list[str] | None = None) -> None:
    parser = make_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == 'doctor':
            result = _doctor()
        elif args.command == 'download':
            from .download import download
            result = download(args.split, args.dir, not args.no_extract)
        elif args.command == 'inspect':
            result = _inspect(args)
        elif args.command == 'synthetic':
            result = _synthetic(args)
        elif args.command == 'run':
            result = _run(args)
        elif args.command == 'sweep':
            result = _sweep(args)
        elif args.command == 'analyze':
            result = _analyze_paths(args.directories, args.out)
        elif args.command == 'profile':
            result = _profile(args)
        else:
            parser.error(f'Unknown action {args.command}')
        _json(result)
    except (RuntimeError, FileNotFoundError, ValueError, ImportError) as exc:
        parser.exit(2, f'blink: {type(exc).__name__}: {exc}\n')
