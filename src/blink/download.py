"""Explicit, opt-in official VisDrone VID downloads via gdown.

Large archives are not bundled in Git. Source archives are Google Drive links
published by https://github.com/VisDrone/VisDrone-Dataset .
"""
from __future__ import annotations
import json
import shutil
import zipfile
from pathlib import Path
from .data import sha256

VID_IDS = {
    'train': '1NSNapZQHar22OYzQYuXCugA3QlMndzvw',
    'val': '1xuG7Z3IhVfGGKMe3Yj6RnrFHqo_d2a1B',
    'test-dev': '1-BEq--FcjshTF1UwUabby_LHhYj41os5',
}


def download(split: str, directory: Path, extract: bool = True) -> dict:
    if split not in VID_IDS:
        raise ValueError(f'Unknown split {split}; choose {", ".join(VID_IDS)}')
    try:
        import gdown
    except ImportError as exc:
        raise RuntimeError('Run `pip install -e ".[research]"` to install gdown') from exc
    directory = Path(directory).expanduser()
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f'VisDrone2019-VID-{split}.zip'
    url = f'https://drive.google.com/uc?id={VID_IDS[split]}'
    if not path.exists():
        result = gdown.download(id=VID_IDS[split], output=str(path), quiet=False,
                                fuzzy=True)
        if not result or not path.exists():
            raise RuntimeError('Download failed (Google Drive quota / permissions possible). '
                               f'Use the official URL manually: {url}')
    with zipfile.ZipFile(path) as archive:
        if archive.testzip() is not None:
            raise ValueError(f'ZIP CRC failure in {path}')
        if extract:
            destination = directory / split
            destination.mkdir(exist_ok=True)
            for member in archive.infolist():
                target = (destination / member.filename).resolve()
                if not target.is_relative_to(destination.resolve()):
                    raise ValueError(f'Unsafe ZIP member path {member.filename}')
            archive.extractall(destination)
    digest = sha256(path)
    result = {'split': split, 'archive': str(path.resolve()), 'sha256': digest,
              'source': url, 'extracted': extract,
              'annotation_format': 'VisDrone2019-VID video 10-column labels'}
    (directory / f'{split}-manifest.json').write_text(json.dumps(result, indent=2) + '\n')
    return result
