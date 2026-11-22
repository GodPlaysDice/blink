"""Verify the official VisDrone ZIP before publishing an extracted dataset."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from urllib.request import urlopen
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4
import zipfile

from .data import resolve_visdrone_root, sha256

# Drive IDs from https://github.com/VisDrone/VisDrone-Dataset . The independent
# SHA-256 reference is the archive mirror at the following immutable revision:
# https://huggingface.co/datasets/AndriiDemk/visDrone_copy/tree/1468f1aa5d6748ddf27c7514c4e25214ba2d0a50
VID_IDS = {
    'train': '1NSNapZQHar22OYzQYuXCugA3QlMndzvw',
    'val': '1xuG7Z3IhVfGGKMe3Yj6RnrFHqo_d2a1B',
    'test-dev': '1-BEq--FcjshTF1UwUabby_LHhYj41os5',
}
ARCHIVE_SHA256 = {
    'train': '3d7ddd2216524c5a12dcb55cee5bedf99f4625f7093bbf446072f40b8d9c1ea6',
    'val': '0e1b44481ad701cec088089ab9630b957b2bf247a759c62eba1bec9a887d3865',
    'test-dev': '5026e6b7565557d9479d890f20a8e34b9c936a80fa8075f345f3df2c8ef6e64a',
}


def _extract(archive_path: Path, stage: Path, digest: str) -> None:
    stage.mkdir()
    hashes = {}
    with zipfile.ZipFile(archive_path) as archive:
        for item in archive.infolist():
            target = (stage / item.filename).resolve()
            if not target.is_relative_to(stage) or target == stage:
                raise ValueError(f'Unsafe ZIP member: {item.filename}')
            if item.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            file_hash = hashlib.sha256()
            # Reading through EOF also checks the ZIP member's CRC.
            with archive.open(item) as src, target.open('xb') as dst:
                for chunk in iter(lambda: src.read(1024 * 1024), b''):
                    dst.write(chunk)
                    file_hash.update(chunk)
            hashes[target] = file_hash.hexdigest()
    root = resolve_visdrone_root(stage)
    files = {p.relative_to(root).as_posix(): h for p, h in hashes.items()
             if p.is_relative_to(root) and p.relative_to(root).parts[0] in ('sequences', 'annotations')}
    if not files:
        raise ValueError('Archive contains no VID sequences or annotations')
    (root / '.blink-extraction.json').write_text(json.dumps({'archive_sha256': digest,
        'files': files}, sort_keys=True) + '\n')


def _extraction_matches(destination: Path, archive_path: Path, digest: str) -> bool:
    try:
        root = resolve_visdrone_root(destination)
        receipt = json.loads((root / '.blink-extraction.json').read_text())
        if not isinstance(receipt, dict) or receipt.get('archive_sha256') != digest:
            return False
        files = receipt.get('files')
        if not isinstance(files, dict) or not files:
            return False
        relative_root = root.relative_to(destination)
        with zipfile.ZipFile(archive_path) as archive:
            members = (Path(item.filename) for item in archive.infolist() if not item.is_dir())
            expected = {p.relative_to(relative_root).as_posix() for p in members
                        if p.is_relative_to(relative_root / 'sequences')
                        or p.is_relative_to(relative_root / 'annotations')}
        actual = {p.relative_to(root).as_posix() for section in ('sequences', 'annotations')
                  for p in (root / section).rglob('*') if p.is_file()}
        return (files.keys() == expected == actual
                and all(sha256(root / name) == value for name, value in files.items()))
    except (OSError, ValueError):
        return False


def _acquire_zip(path: Path, stage: Path, split: str, expected: str) -> str:
    if path.is_file():
        if sha256(path) == expected:
            return 'cached'
        bad = path.with_name(f'{path.name}.invalid-{uuid4().hex[:8]}')
        path.rename(bad)
    temporary = stage / 'download.zip'
    source = f'https://drive.google.com/uc?id={VID_IDS[split]}'
    try:
        import gdown
        from gdown.exceptions import FileURLRetrievalError
        try:
            result = gdown.download(id=VID_IDS[split], output=str(temporary), quiet=False)
        except FileURLRetrievalError as exc:
            raise OSError('Google Drive refused the download') from exc
        if not result or not temporary.is_file():
            raise OSError('Empty Google Drive download')
        _verify_download(temporary, path, expected)
    except (ImportError, OSError, RuntimeError, ValueError) as drive_error:
        # The same ZIP is available by immutable revision when Drive limits
        # access. Both download paths pass the identical digest check below.
        source = ('https://huggingface.co/datasets/AndriiDemk/visDrone_copy/resolve/'
                  f'1468f1aa5d6748ddf27c7514c4e25214ba2d0a50/{path.name}')
        try:
            # The mirror is a fixed HTTPS URL and the split is enumerated before download.
            with urlopen(source, timeout=60) as response, temporary.open('wb') as output:  # noqa: S310
                shutil.copyfileobj(response, output, length=1024 * 1024)
        except OSError as exc:
            raise RuntimeError(f'Download failed via Drive ({drive_error}) and archive mirror ({exc}). '
                               f'Place the official ZIP at {path} and retry.') from exc
        _verify_download(temporary, path, expected)
    os.replace(temporary, path)
    return source


def _verify_download(temporary: Path, path: Path, expected: str) -> None:
    actual = sha256(temporary)
    if actual != expected:
        bad = path.with_name(f'{path.name}.invalid-{uuid4().hex[:8]}')
        temporary.rename(bad)
        raise ValueError(f'Archive SHA-256 mismatch: {actual}, expected {expected}. Preserved at {bad}')


def download(split: str, directory: Path, extract: bool = True) -> dict:
    if split not in VID_IDS:
        raise ValueError(f'Unknown split {split}; choose {list(VID_IDS)}')
    directory = Path(directory).expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f'VisDrone2019-VID-{split}.zip'
    expected = ARCHIVE_SHA256[split]
    result = {'split': split, 'archive': str(path), 'sha256': expected,
              'source': f'https://drive.google.com/uc?id={VID_IDS[split]}', 'extracted': extract,
              'annotation_format': 'VisDrone2019-VID video 10-column labels'}
    # GCP/Linux and the local macOS bench both support this advisory lock. It is
    # released on process exit, including a killed download.
    with (directory / f'.{split}.lock').open('a') as lock, TemporaryDirectory(dir=directory) as scratch:
        if os.name == 'nt':
            import msvcrt
            import time
            while True:
                try:
                    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError as exc:
                    if exc.errno not in (11, 13):
                        raise
                    time.sleep(0.25)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX)
        stage = Path(scratch)
        result['retrieved_from'] = _acquire_zip(path, stage, split, expected)
        if extract:
            destination = directory / split
            if not _extraction_matches(destination, path, expected):
                _extract(path, stage / 'extracted', expected)
                backup = None
                if destination.exists():
                    # Preserve manually extracted or damaged data for inspection.
                    backup = directory / f'{split}.previous-{uuid4().hex[:8]}'
                    destination.rename(backup)
                    result['previous_extraction'] = str(backup)
                try:
                    os.replace(stage / 'extracted', destination)
                except OSError:
                    if backup is not None:
                        backup.rename(destination)
                    raise
        tmp_receipt = stage / 'receipt.json'
        tmp_receipt.write_text(json.dumps(result, indent=2) + '\n')
        os.replace(tmp_receipt, directory / f'{split}-manifest.json')
    return result
