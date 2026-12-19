"""Find the source sequence for figures 1, 2 and 9 without storing it in Git."""

import os
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def sequence_dir() -> Path:
    root = Path(__file__).resolve().parents[2] / "data" / "visdrone" / "val"
    root = Path(os.environ.get("BLINK_VAL", root))
    name = "uav0000137_00458_v"
    matches = [path for path in root.glob(f"**/sequences/{name}") if path.is_dir()]
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected one sequences/{name} under {root}. Set BLINK_VAL to the validation split."
        )
    return matches[0]
