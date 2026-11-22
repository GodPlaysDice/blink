"""Small explicit data contracts shared by detector, tracker, and evaluator."""
from __future__ import annotations
from dataclasses import dataclass, replace
from math import isfinite
from pathlib import Path


@dataclass(frozen=True)
class Box:
    x1: float
    y1: float
    x2: float
    y2: float

    def __post_init__(self) -> None:
        if not all(isfinite(v) for v in (self.x1, self.y1, self.x2, self.y2)):
            raise ValueError(f'Box coordinates must be finite: {self}')
        if self.x2 <= self.x1 or self.y2 <= self.y1:
            raise ValueError(f"Invalid non-positive box: {self}")

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    def translate(self, dx: float, dy: float) -> Box:
        return replace(self, x1=self.x1 + dx, x2=self.x2 + dx,
                       y1=self.y1 + dy, y2=self.y2 + dy)

    def clipped(self, width: int, height: int) -> Box | None:
        x1 = min(max(self.x1, 0.0), float(width))
        y1 = min(max(self.y1, 0.0), float(height))
        x2 = min(max(self.x2, 0.0), float(width))
        y2 = min(max(self.y2, 0.0), float(height))
        return Box(x1, y1, x2, y2) if x2 > x1 and y2 > y1 else None

    def xywh(self) -> tuple[float, float, float, float]:
        return (self.x1, self.y1, self.width, self.height)

    def xyxy(self) -> list[float]:
        return [self.x1, self.y1, self.x2, self.y2]


@dataclass(frozen=True)
class Detection:
    box: Box
    label: int  # VisDrone class ID 1..10 (or synthetic toy ID)
    score: float = 1.0
    track_id: int = -1
    source: str = "detector"

    def __post_init__(self) -> None:
        if not isfinite(self.score):
            raise ValueError(f'Detection score must be finite: {self.score}')


@dataclass(frozen=True)
class Annotation:
    frame_index: int
    target_id: int
    detection: Detection
    score: int = 1
    truncation: int = 0
    occlusion: int = 0


@dataclass(frozen=True)
class Frame:
    sequence: str
    index: int
    path: Path
    annotations: tuple[Annotation, ...] = ()
