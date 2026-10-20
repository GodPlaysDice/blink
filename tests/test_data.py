from pathlib import Path
import pytest
from blink.data import parse_annotation_file, discover_sequences, verify_dataset, COCO_PILOT_CLASSES
from blink.synthetic import generate


def test_synthetic_fixture_load_and_annotations(tmp_path: Path):
    root = generate(tmp_path, frames=10, size=160)
    seqs = discover_sequences(root)
    assert len(seqs) == 1 and len(seqs[0]) == 10
    assert seqs[0][0].index == 1
    assert len(seqs[0][0].annotations) == 1
    assert seqs[0][-1].annotations[-1].detection.label == 9
    assert verify_dataset(root)['frames'] == 10


def test_full_annotation_schema_and_ignore(tmp_path: Path):
    p = tmp_path / 'seq.txt'
    p.write_text('1,100,4,5,15,20,1,4,0,0\n1,-1,0,0,10,10,0,0,0,0\n')
    parsed = parse_annotation_file(p)
    assert len(parsed[1]) == 2
    assert parsed[1][0].detection.box.xywh() == (4,5,15,20)
    assert parsed[1][1].score == 0


def test_fail_on_det_eight_columns(tmp_path: Path):
    p = tmp_path / 'det.txt'
    p.write_text('1,2,3,4,1,4,0,0\n')
    with pytest.raises(ValueError, match='10 VID'):
        parse_annotation_file(p)


def test_strict_restricted_classes():
    assert set(COCO_PILOT_CLASSES) == {3,4,6,9,10}
    assert 1 not in COCO_PILOT_CLASSES and 2 not in COCO_PILOT_CLASSES


def test_missing_data_fails_clearly(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        discover_sequences(tmp_path/'not-there')
