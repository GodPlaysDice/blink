import csv
import json
from pathlib import Path
from blink.synthetic import generate
from blink.detectors import ToyDetector
from blink.runner import run_dataset
from blink.policies import Policy
from blink.cli import main


def test_all_policies_complete_and_export(tmp_path: Path):
    data = generate(tmp_path/'dataset', frames=12, size=180)
    calls=[]
    for name in ('full','fixed','frame_diff','uncertainty','predictive'):
        result = run_dataset(data,tmp_path/name,ToyDetector(),
                             Policy(name,interval=4,novelty_threshold=.03,max_refresh=5),
                             warmup=0)
        assert result['frames'] == 12
        assert result['quality']['events']['eligible'] == 2
        calls.append(result['detector_calls'])
        m = json.loads((tmp_path/name/'metrics.json').read_text())
        assert m['policy']['name'] == name
        assert m['environment']['device'] == 'cpu'
        with (tmp_path/name/'timings.csv').open() as fp:
            assert len(list(csv.DictReader(fp))) == 12
        lines = (tmp_path/name/'predictions_visdrone'/'toy_drone_001.txt').read_text().splitlines()
        assert all(len(x.split(',')) == 10 and x.split(',')[1] == '-1' for x in lines)
    assert calls[0] == 12
    assert all(n < 12 for n in calls[1:])


def test_no_groundtruth_in_runtime_policy_decisions(tmp_path: Path):
    data = generate(tmp_path/'dataset', frames=10, size=170)
    one = run_dataset(data,tmp_path/'one',ToyDetector(),Policy('predictive'), warmup=0)
    anno = data/'annotations'/'toy_drone_001.txt'
    # Completely erase the labels after first run. Trigger decisions must be identical.
    anno.write_text('')
    two = run_dataset(data,tmp_path/'two',ToyDetector(),Policy('predictive'), warmup=0)
    a = list(csv.DictReader((tmp_path/'one'/'timings.csv').open()))
    b = list(csv.DictReader((tmp_path/'two'/'timings.csv').open()))
    assert [x['action'] for x in a] == [x['action'] for x in b]
    assert [x['reason'] for x in a] == [x['reason'] for x in b]
    assert one['quality']['events']['eligible'] == 2
    assert two['quality']['events']['eligible'] == 0


def test_cli_synthetic_and_analysis(tmp_path: Path):
    main(['synthetic','--out',str(tmp_path/'smoke'),'--frames','8','--size','100'])
    data = json.loads((tmp_path/'smoke'/'summary.json').read_text())
    assert data['research_benchmark_valid'] is False
    assert len(data['policies']) == 5
    main(['analyze',str(tmp_path/'smoke'/'full'),str(tmp_path/'smoke'/'fixed'),
          '--out',str(tmp_path/'comparison.csv')])
    assert (tmp_path/'comparison.csv').exists()


def test_true_pilot_tracking_overhead_and_predecision_uncertainty(tmp_path: Path):
    data = generate(tmp_path / 'data', frames=9, size=160)
    result = run_dataset(data, tmp_path / 'out', ToyDetector(),
                         Policy('uncertainty', uncertainty_threshold=.07,
                                max_refresh=8), warmup=0)
    assert result['cpu_tracking_gate_ms_per_frame'] >= result['cpu_prediction_gate_ms_per_frame']
    with (tmp_path / 'out' / 'timings.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    assert 'association_ms' in rows[0]
    assert all(float(row['association_ms']) == 0 for row in rows if row['action'] == '0')
    # The score that caused an uncertainty refresh must not be overwritten by observe().
    for row in rows:
        if row['reason'] == 'uncertainty':
            assert float(row['uncertainty_score']) >= .07


def test_annotation_preview_reaches_requested_number(tmp_path: Path):
    from blink.cli import _inspect, make_parser
    data = generate(tmp_path / 'data', frames=14, size=96)
    parser = make_parser()
    args = parser.parse_args(['inspect','--data',str(data),'--out',str(tmp_path / 'out'),
                              '--preview-count','10'])
    report = _inspect(args)
    assert report['previews_written'] == 10
    assert len(list((tmp_path / 'out').glob('*.jpg'))) == 10


def test_long_synthetic_sequence_labels_match_visible_objects(tmp_path):
    import cv2
    from blink.data import discover_sequences
    from blink.evaluation import evaluate_sequence

    frames = discover_sequences(generate(tmp_path, frames=110, size=80))[0]
    detector = ToyDetector()
    outputs = {}
    for frame in frames:
        for annotation in frame.annotations:
            box = annotation.detection.box
            assert box == box.clipped(80, 80)
        outputs[frame.index] = detector.detect(cv2.imread(str(frame.path)))[0]
    result = evaluate_sequence(frames, outputs, detector.supported_classes)
    assert (result['tp'], result['fp'], result['fn']) == (166, 0, 0)
