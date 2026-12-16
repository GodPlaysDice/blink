"""One CLI for reproducible setup verification, datasets and experiments."""
from __future__ import annotations
import argparse
import json
import platform
import sys
import sysconfig
from pathlib import Path
from .policies import Policy


def _json(data: dict) -> None:
    print(json.dumps(data, indent=2, sort_keys=True, allow_nan=False))


def _reference_config() -> Path:
    relative = Path('configs/reference.yaml')
    if relative.is_file():
        return relative
    package = Path(__file__).resolve().parent
    checkout = package.parent.parent
    if package.parent.name == 'src' and (checkout / relative).is_file():
        return checkout / relative
    return Path(sysconfig.get_path('data')) / 'share/blink-hpml' / relative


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
    from .watch import add_watch_parser
    add_watch_parser(sub)
    from .matrix import VARIANTS
    matrix = sub.add_parser('matrix', help='Benchmark all eight detector variants across three policies')
    matrix.add_argument('--config', type=Path, help='Experiment YAML (defaults to the reference config)')
    matrix.add_argument('--data', type=Path, default=Path('data/visdrone/val'))
    matrix.add_argument('--out', type=Path, default=Path('runs/matrix'))
    matrix.add_argument('--group', choices=['development', 'heldout'], default='development')
    matrix.add_argument('--policy', action='append', help='Select a configured policy (repeatable)')
    matrix.add_argument('--run', action='append', choices=VARIANTS, help='Select a variant (repeatable)')
    matrix.add_argument('--repeats', type=int, help='Passes per combination (default: comparison.repeats)')
    matrix.add_argument('--qualification', type=Path,
                        help='Qualification from this GPU (otherwise qualify automatically)')
    matrix.add_argument('--dry-run', action='store_true', help='Print the plan without running the GPU')
    for name, help_text in (
            ('qualify', 'Qualify the current GPU on the 30-frame VisDrone pilot'),
            ('compare', 'Run or preview the frozen, repeated comparison')):
        cmd = sub.add_parser(name, help=help_text)
        cmd.add_argument('--config', type=Path, help='Experiment YAML. Defaults to the reference config')
        cmd.add_argument('--data', type=Path, default=Path('data/visdrone/val'))
        cmd.add_argument('--out', type=Path, default=Path('runs') / name)
        if name == 'compare':
            cmd.add_argument('--dry-run', action='store_true')
            cmd.add_argument('--group', choices=['development', 'heldout'], default='development')
            cmd.add_argument('--qualification', type=Path, help='Qualification receipt from this GPU')
    verify = sub.add_parser('verify', help='Exercise and verify the offline synthetic release fixture')
    verify.add_argument('--out', type=Path, default=Path('runs/verification'))
    for name in ('validate', 'rescore'):
        cmd = sub.add_parser(name, help='Validate a run bundle' if name == 'validate'
                             else 'Reproduce quality and discovery scores from saved detections')
        cmd.add_argument('run_dir', type=Path)
        if name == 'rescore':
            cmd.add_argument('--data', type=Path, help='Relocated VisDrone split directory')
    for name in ('run','sweep'):
        cmd = sub.add_parser(name, help='Real-data run' if name == 'run'
                             else 'Policy sweep on real VisDrone images')
        cmd.add_argument('--config', type=Path, help='Frozen YAML. Defaults to configs/reference.yaml for configured runs')
        cmd.add_argument('--group', choices=['qualification','development','heldout'],
                         help='Named windows (development by default for configured runs)')
        cmd.add_argument('--data', type=Path, default=Path('data/visdrone/val'))
        cmd.add_argument('--out', type=Path, default=Path('runs/real'))
        cmd.add_argument('--detector', choices=['torchvision','toy'], default=argparse.SUPPRESS)
        cmd.add_argument('--arch', choices=['mobile320','resnet50fpnv2'], default=argparse.SUPPRESS)
        cmd.add_argument('--checkpoint', default=argparse.SUPPRESS, help='Verified 10-class TorchVision checkpoint path')
        cmd.add_argument('--device', choices=['auto','cuda','cpu'], default=argparse.SUPPRESS)
        cmd.add_argument('--precision', choices=['fp32','amp'], default=argparse.SUPPRESS)
        cmd.add_argument('--score', type=float, default=argparse.SUPPRESS)
        cmd.add_argument('--limit-sequences', type=int, default=argparse.SUPPRESS)
        cmd.add_argument('--limit-frames', type=int, default=argparse.SUPPRESS)
        cmd.add_argument('--warmup', type=int, default=argparse.SUPPRESS)
        cmd.add_argument('--fps', type=float, default=argparse.SUPPRESS)
        cmd.add_argument('--paced', action='store_true', default=argparse.SUPPRESS)
        cmd.add_argument('--video', action='store_true', default=argparse.SUPPRESS)
        cmd.add_argument('--camera-compensation', action='store_true', default=argparse.SUPPRESS)
        cmd.add_argument('--max-refresh', type=int, default=argparse.SUPPRESS)
        cmd.add_argument('--novelty', type=float, default=argparse.SUPPRESS)
        cmd.add_argument('--uncertainty', type=float, default=argparse.SUPPRESS)
        cmd.add_argument('--interval', type=int, default=argparse.SUPPRESS)
        if name == 'run':
            cmd.add_argument('--policy', choices=['full','fixed','frame_diff',
                                                 'uncertainty','predictive'], default=argparse.SUPPRESS)
    perf = sub.add_parser('performance', help='Report stage costs from a completed unprofiled run')
    perf.add_argument('run_dir', type=Path)
    analyze = sub.add_parser('analyze', help='Aggregate run summaries into a comparison CSV')
    analyze.add_argument('directories', nargs='+', type=Path)
    analyze.add_argument('--out', type=Path, default=Path('runs/comparison.csv'))
    analyze.add_argument('--matched-gpu', action='store_true',
                         help='Require measured GPU cost within the declared tolerance')
    analyze.add_argument('--tolerance', type=float, default=.05,
                         help='Maximum relative GPU time difference for --matched-gpu')
    prof = sub.add_parser('profile', help='Collect separate PyTorch profiler trace (not benchmark)')
    prof.add_argument('--data', type=Path, default=Path('data/visdrone/val'))
    prof.add_argument('--out', type=Path, default=Path('runs/profiler_trace.json'))
    prof.add_argument('--arch', choices=['mobile320','resnet50fpnv2'], default='mobile320')
    prof.add_argument('--device', choices=['auto','cuda','cpu'], default='auto')
    prof.add_argument('--checkpoint')
    pipeline = sub.add_parser('profile-pipeline', help='Trace a policy on a configured development clip')
    pipeline.add_argument('--config', type=Path, help='Experiment YAML. Defaults to the reference config')
    pipeline.add_argument('--data', type=Path, default=Path('data/visdrone/val'))
    pipeline.add_argument('--out', type=Path, default=Path('runs/profile-pipeline'))
    pipeline.add_argument('--policy', default='full', help='Policy name in the experiment config')
    pipeline.add_argument('--frames', type=int, default=8,
                          help='Maximum frames to trace from the first development window')
    return parser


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
            data['warning'] = 'GPU detected. Detector/data/evaluation still require validation.'
    except (ImportError, OSError, RuntimeError) as exc:
        data['torch_status'] = str(exc)
    return data


def _inspect(args):
    import cv2
    from .data import discover_sequences, verify_sequences, VISDRONE_CLASSES
    seqs = discover_sequences(args.data, limit_sequences=args.limit_sequences)
    report = verify_sequences(args.data, seqs)
    from .artifacts import reserve_directory
    args.out = reserve_directory(args.out)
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
    report['output_directory'] = str(args.out)
    report['previews_written'] = previews
    (args.out / 'dataset_report.json').write_text(json.dumps(report, indent=2)+'\n')
    return report


def _synthetic(args):
    from .synthetic import generate
    from .runner import run_dataset
    from .detectors import ToyDetector
    from .artifacts import reserve_directory
    names = [p.strip() for p in args.policies.split(',') if p.strip()]
    if not names or len(names) != len(set(names)):
        raise ValueError('Synthetic fixture requires a nonempty list of distinct policies')
    policies = [Policy(name=name, interval=4, novelty_threshold=0.02,
                       uncertainty_threshold=0.5, max_refresh=7) for name in names]
    args.out = reserve_directory(args.out)
    root = generate(args.out / 'toy_data', args.frames, args.size)
    results = {}
    for policy in policies:
        results[policy.name] = run_dataset(root, args.out / policy.name, ToyDetector(), policy,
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


def _run_or_sweep(args):
    from .artifacts import reserve_directory
    from .campaign import analyze, detector_from_config
    from .config import load_config, validate_config
    from .data import VISDRONE_CLASSES, sha256
    from .detectors import ToyDetector
    from .runner import run_dataset

    config_path = args.config or _reference_config()
    config = load_config(config_path)
    # Explicit historical CLI settings still work for one-off runs. A named
    # config and a competing override would be ambiguous in a frozen campaign.
    model_keys = {'detector': 'backend', 'arch': 'architecture', 'device': 'device',
                  'precision': 'precision', 'score': 'score_threshold', 'checkpoint': 'checkpoint'}
    run_keys = {'fps': 'fps', 'paced': 'paced', 'warmup': 'warmup'}
    policy_keys = {'interval': 'interval', 'max_refresh': 'max_refresh',
                   'novelty': 'novelty_threshold', 'uncertainty': 'uncertainty_threshold',
                   'camera_compensation': 'compensate_camera'}
    overrides = [k for k in (*model_keys, *run_keys, *policy_keys, 'limit_frames',
                              'limit_sequences') if hasattr(args, k)]
    if args.config and overrides:
        raise ValueError('Set these options in the named config: ' + ', '.join(overrides))
    prefix_requested = hasattr(args, 'limit_sequences') or hasattr(args, 'limit_frames')
    if args.group and prefix_requested:
        raise ValueError('Choose a named --group or prefix limits, since they select different frames')
    if min(getattr(args, 'limit_sequences', 0), getattr(args, 'limit_frames', 0)) < 0:
        raise ValueError('Sequence and frame limits must be nonnegative')
    model = config['model']
    for src, dst in model_keys.items():
        if hasattr(args, src):
            model[dst] = getattr(args, src)
    if model['backend'] == 'toy' and any(hasattr(args, k) for k in model_keys):
        if (getattr(args, 'device', 'cpu') == 'cuda' or getattr(args, 'precision', 'fp32') == 'amp'
                or hasattr(args, 'arch') or hasattr(args, 'checkpoint')):
            raise ValueError('The toy detector uses CPU and fp32 and has no learned architecture or checkpoint')
        model.update(weights='toy', architecture='toy', device='cpu', precision='fp32',
                     evaluated_visdrone_ids=list(ToyDetector.supported_classes))
        model.pop('checkpoint', None)
        model.pop('sha256', None)
    elif hasattr(args, 'checkpoint'):
        checkpoint = Path(args.checkpoint).expanduser().resolve()
        model.update(weights='custom', checkpoint=str(checkpoint), sha256=sha256(checkpoint),
                     evaluated_visdrone_ids=list(VISDRONE_CLASSES))
    for src, dst in run_keys.items():
        if hasattr(args, src):
            config['run'][dst] = getattr(args, src)
    policies = config['policies']
    if args.command == 'run':
        name = getattr(args, 'policy', 'full')
        policies = [p for p in policies if p['name'] == name]
        if not policies:
            raise ValueError(f'Policy {name!r} is missing from the config')
    for policy in policies:
        for src, dst in policy_keys.items():
            if hasattr(args, src):
                policy[dst] = getattr(args, src)
    grid = config.get('sweep', {})
    if args.command == 'sweep' and grid:
        for option, axis in [('interval', 'intervals'), ('novelty', 'novelty_thresholds'),
                             ('uncertainty', 'uncertainty_thresholds')]:
            if hasattr(args, option):
                grid[axis] = [getattr(args, option)]
        calibration = []
        for item in policies:
            name = item['name']
            if name == 'fixed':
                values = [('interval', n) for n in grid['intervals']]
            elif name in ('frame_diff', 'predictive'):
                values = [('novelty_threshold', t) for t in grid['novelty_thresholds']]
            elif name == 'uncertainty':
                values = [('uncertainty_threshold', t) for t in grid['uncertainty_thresholds']]
            else:
                values = []
            calibration.extend([dict(item, **{key: val}) for key, val in values] or [item.copy()])
        policies = calibration
    manual_prefix = prefix_requested or (getattr(args, 'detector', None) == 'toy'
                                         and not args.config and not args.group)
    windows = None if manual_prefix else config['windows'][args.group or 'development']
    if overrides:
        validate_config(config, config_path)
    detector = detector_from_config(config)
    if any(hasattr(args, k) for k in model_keys):
        model['device'] = detector.device
    run = config['run']
    directory = args.out if args.command == 'run' else reserve_directory(args.out)
    paths = []
    for i, policy in enumerate(policies):
        dirname = policy['name'] if args.command == 'run' else f"{i:02d}_{policy['name']}"
        result = run_dataset(
            args.data, directory / dirname, detector, Policy(**policy),
            limit_sequences=getattr(args, 'limit_sequences', 1 if manual_prefix else 0),
            limit_frames=getattr(args, 'limit_frames', 30 if manual_prefix else 0),
            fps=run['fps'], paced=run['paced'], warmup=run['warmup'],
            save_video=getattr(args, 'video', False), windows=windows,
            tracker_max_age=run['tracker_max_age'], config=config)
        if args.command == 'run':
            return result
        paths.append(Path(result['run_dir']))
    return analyze(paths, directory / 'comparison.csv')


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
        elif args.command in ('run', 'sweep'):
            result = _run_or_sweep(args)
        elif args.command == 'verify':
            from .campaign import verify
            result = verify(args.out)
        elif args.command == 'matrix':
            from .config import load_config
            from .matrix import benchmark_matrix
            config = load_config(args.config or _reference_config())
            result = benchmark_matrix(config, args.data, args.out, group=args.group,
                                      policies=args.policy, variants=args.run,
                                      repeats=args.repeats, dry_run=args.dry_run,
                                      qualification=args.qualification)
        elif args.command in ('compare', 'qualify'):
            from .campaign import compare, qualify
            from .config import load_config
            config = load_config(args.config or _reference_config())
            if args.command == 'qualify':
                result = qualify(config, args.data, args.out)
            else:
                result = compare(config, args.data, args.out, dry_run=args.dry_run,
                                 group=args.group, qualification=args.qualification)
        elif args.command == 'validate':
            from .artifacts import validate_bundle
            metrics = validate_bundle(args.run_dir)
            result = {'run_id': metrics['run_id'], 'frames': metrics['frames'], 'status': 'complete'}
        elif args.command == 'rescore':
            from .rescore import rescore_run
            result = rescore_run(args.run_dir, args.data)
            if not result['matches_saved_quality']:
                raise ValueError('Recomputed scores disagree with the saved run')
        elif args.command == 'watch':
            from .watch import run_watch
            result = run_watch(args)
        elif args.command == 'performance':
            from .performance import performance_report
            result = performance_report(args.run_dir)
        elif args.command == 'analyze':
            from .campaign import analyze
            result = analyze(args.directories, args.out, matched_gpu=args.matched_gpu,
                             tolerance=args.tolerance)
        elif args.command == 'profile':
            result = _profile(args)
        elif args.command == 'profile-pipeline':
            from .config import load_config
            from .profiling import profile_pipeline
            config = load_config(args.config or _reference_config())
            result = profile_pipeline(config, args.data, args.out, args.policy, args.frames)
        else:
            parser.error(f'Unknown action {args.command}')
        _json(result)
    except (RuntimeError, OSError, ValueError, ImportError) as exc:
        parser.exit(2, f'blink: {type(exc).__name__}: {exc}\n')
