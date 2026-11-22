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


def test_named_window_is_portable_and_detects_changes(tmp_path):
    import shutil
    from blink.data import input_fingerprint, window_inventory

    root = generate(tmp_path / 'first', frames=14, size=160)
    sequence = discover_sequences(root)[0][0].sequence
    windows = [{'sequence': sequence, 'start': 2, 'end': 12}]
    selected = discover_sequences(root, windows=windows)
    assert [f.index for f in selected[0]] == list(range(2, 13))
    assert window_inventory(root, windows[0], (4, 9))['new_after_start'] >= 1
    baseline = input_fingerprint(root, selected)
    copy = tmp_path / 'moved'
    shutil.copytree(root, copy)
    assert input_fingerprint(copy, discover_sequences(copy, windows=windows)) == baseline
    selected[0][-1].path.write_bytes(b'changed')
    assert input_fingerprint(root, selected) != baseline
    with pytest.raises(ValueError, match='Missing source frame'):
        discover_sequences(root, windows=[{**windows[0], 'end': 33}])
    with pytest.raises(ValueError, match='prefix'):
        discover_sequences(root, limit_frames=1, windows=windows)


def test_verified_extraction_recovers_and_rejects_substitution(tmp_path, monkeypatch):
    import zipfile
    from blink import download as downloads
    from blink.data import input_fingerprint, resolve_visdrone_root, sha256

    source = generate(tmp_path / 'source', frames=8, size=160)
    archive_path = tmp_path / 'VisDrone2019-VID-val.zip'
    with zipfile.ZipFile(archive_path, 'w') as archive:
        for p in source.rglob('*'):
            if p.is_file():
                archive.write(p, f'release/{p.relative_to(source).as_posix()}')
    monkeypatch.setitem(downloads.ARCHIVE_SHA256, 'val', sha256(archive_path))
    result = downloads.download('val', tmp_path)
    assert result['extracted'] and 'previous_extraction' not in result
    root = resolve_visdrone_root(tmp_path / 'val')
    seq = discover_sequences(root)
    baseline = input_fingerprint(root, seq)
    assert 'previous_extraction' not in downloads.download('val', tmp_path)
    seq[0][0].path.write_bytes(b'truncated')
    with pytest.raises(ValueError, match='archive receipt'):
        input_fingerprint(root, seq)
    repaired = downloads.download('val', tmp_path)
    assert Path(repaired['previous_extraction']).is_dir()
    assert input_fingerprint(root, discover_sequences(root)) == baseline


def test_bad_cached_download_is_preserved_and_retried(tmp_path, monkeypatch):
    import hashlib
    import io
    import sys
    import zipfile
    from blink import download as downloads

    content = io.BytesIO()
    with zipfile.ZipFile(content, 'w') as archive:
        archive.writestr('sample', b'reference')
    good = content.getvalue()
    path = tmp_path / 'VisDrone2019-VID-val.zip'
    path.write_bytes(b'broken transfer')
    monkeypatch.setitem(sys.modules, 'gdown', None)
    monkeypatch.setattr(downloads, 'urlopen', lambda *args, **kwargs: io.BytesIO(good))
    monkeypatch.setitem(downloads.ARCHIVE_SHA256, 'val', hashlib.sha256(good).hexdigest())
    record = downloads.download('val', tmp_path, extract=False)
    assert record['retrieved_from'].startswith('https://huggingface.co/')
    assert path.read_bytes() == good
    assert next(tmp_path.glob('*.invalid-*')).read_bytes() == b'broken transfer'


def test_preserves_subpixel_geometry_and_exact_ids(tmp_path):
    path = tmp_path / 'seq.txt'
    path.write_text('1.0,9007199254740993,3.25,1.5,4.25,8.75,1,4,0,0\n')
    annotation, = parse_annotation_file(path)[1]
    assert annotation.target_id == 9007199254740993
    assert annotation.detection.box.xywh() == (3.25, 1.5, 4.25, 8.75)


@pytest.mark.parametrize(('index', 'bad_value'), [(0, '1.2'), (1, '2.5'), (2, 'inf'), (6, '2')])
def test_invalid_annotation_does_not_silently_change_ground_truth(tmp_path, index, bad_value):
    fields = '1,2,0,0,10,10,1,4,0,0'.split(',')
    fields[index] = bad_value
    path = tmp_path / 'seq.txt'
    path.write_text(','.join(fields))
    with pytest.raises(ValueError, match='seq.txt:1:'):
        parse_annotation_file(path)


def test_inspection_checks_unsampled_frames_and_label_alignment(tmp_path):
    root = generate(tmp_path, frames=8, size=160)
    seq, = discover_sequences(root)
    seq[-1].path.unlink()
    with pytest.raises(ValueError, match='missing source frame 8'):
        verify_dataset(root)
    seq[-1].path.write_bytes(b'incomplete image')
    with pytest.raises(ValueError, match='Unable to decode.*0000008'):
        verify_dataset(root)


def test_inspection_detects_dimension_changes_inside_sequence(tmp_path):
    import cv2

    root = generate(tmp_path, frames=4, size=96)
    seq, = discover_sequences(root)
    image = cv2.imread(str(seq[-1].path))
    assert cv2.imwrite(str(seq[-1].path), cv2.resize(image, (112, 96)))
    with pytest.raises(ValueError, match='dimensions changed in toy_drone_001 at frame 4'):
        verify_dataset(root)


@pytest.mark.parametrize('damage', ['missing_member', 'invalid_receipt', 'unexpected_member'])
def test_cached_archive_repairs_incomplete_extraction_inventory(tmp_path, monkeypatch, damage):
    import json
    import zipfile
    from blink import download as downloads
    from blink.data import resolve_visdrone_root, sha256

    source = generate(tmp_path / 'source', frames=8, size=160)
    path = tmp_path / 'VisDrone2019-VID-val.zip'
    with zipfile.ZipFile(path, 'w') as archive:
        for member in source.rglob('*'):
            if member.is_file():
                archive.write(member, f'release/{member.relative_to(source).as_posix()}')
    monkeypatch.setitem(downloads.ARCHIVE_SHA256, 'val', sha256(path))
    downloads.download('val', tmp_path)
    root = resolve_visdrone_root(tmp_path / 'val')
    receipt_path = root / '.blink-extraction.json'
    receipt = json.loads(receipt_path.read_text())
    if damage == 'missing_member':
        member = next(iter(receipt['files']))
        del receipt['files'][member]
        (root / member).unlink()
    elif damage == 'unexpected_member':
        (root / 'annotations' / 'other.txt').write_text('')
    else:
        receipt['files'] = ['incomplete']
    receipt_path.write_text(json.dumps(receipt))
    result = downloads.download('val', tmp_path)
    assert Path(result['previous_extraction']).is_dir()
    assert verify_dataset(root)['frames'] == 8


def test_drive_checksum_mismatch_retries_the_pinned_mirror(tmp_path, monkeypatch):
    import hashlib
    import io
    import sys
    from types import ModuleType
    from blink import download as downloads

    def partial_drive_download(*, id, output, quiet):
        Path(output).write_bytes(b'incomplete')
        return output

    drive = ModuleType('gdown')
    drive.download = partial_drive_download
    exceptions = ModuleType('gdown.exceptions')
    exceptions.FileURLRetrievalError = OSError
    monkeypatch.setitem(sys.modules, 'gdown', drive)
    monkeypatch.setitem(sys.modules, 'gdown.exceptions', exceptions)
    expected = b'complete archive'
    monkeypatch.setattr(downloads, 'urlopen', lambda *a, **k: io.BytesIO(expected))
    monkeypatch.setitem(downloads.ARCHIVE_SHA256, 'val', hashlib.sha256(expected).hexdigest())
    record = downloads.download('val', tmp_path, extract=False)
    assert Path(record['archive']).read_bytes() == expected
    assert record['retrieved_from'].startswith('https://huggingface.co/')
    assert next(tmp_path.glob('*.invalid-*')).read_bytes() == b'incomplete'
