"""Box matching deliberately has no annotation dependencies."""
from __future__ import annotations
from .types import Box, Detection


def iou(a: Box, b: Box) -> float:
    x1, y1 = max(a.x1, b.x1), max(a.y1, b.y1)
    x2, y2 = min(a.x2, b.x2), min(a.y2, b.y2)
    inter = max(x2 - x1, 0) * max(y2 - y1, 0)
    union = a.width * a.height + b.width * b.height - inter
    return float(inter / union) if union > 0 else 0.0


def match_detections(pred: list[Detection], gt: list[Detection],
                     threshold: float = 0.5) -> list[tuple[int, int, float]]:
    """Greedy score/IoU matching. Not the official VisDrone AP evaluator."""
    candidates = [(iou(p.box, g.box), pi, gi) for pi, p in enumerate(pred)
                  for gi, g in enumerate(gt) if p.label == g.label]
    candidates.sort(reverse=True)
    pm, gm, matches = set(), set(), []
    for score, pi, gi in candidates:
        if score < threshold:
            break
        if pi not in pm and gi not in gm:
            matches.append((pi, gi, score))
            pm.add(pi)
            gm.add(gi)
    return matches
