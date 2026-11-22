"""Causal, interpretable detect-or-track scheduling policies."""
from __future__ import annotations
from dataclasses import dataclass
from math import isfinite
from time import perf_counter
import cv2
import numpy as np


@dataclass(frozen=True)
class Policy:
    name: str = 'predictive'
    interval: int = 4
    novelty_threshold: float = 0.04
    uncertainty_threshold: float = 0.60
    max_refresh: int = 12
    compensate_camera: bool = False

    def __post_init__(self):
        if self.name not in ('full', 'fixed', 'frame_diff', 'uncertainty', 'predictive'):
            raise ValueError(f'Unknown policy {self.name}')
        for name in ('interval', 'max_refresh'):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f'{name} must be a positive integer')
        for name in ('novelty_threshold', 'uncertainty_threshold'):
            value = getattr(self, name)
            if type(value) not in (int, float) or not isfinite(value) or value < 0:
                raise ValueError(f'{name} must be finite and nonnegative')
        if self.novelty_threshold > 1:
            raise ValueError('novelty_threshold must be <= 1')
        if type(self.compensate_camera) is not bool:
            raise ValueError('compensate_camera must be true or false')

    @property
    def needs_novelty(self) -> bool:
        return self.name in {'frame_diff', 'predictive'}

    def decide(self, index: int, refresh_age: int, novelty: float,
               uncertainty: float) -> tuple[bool, str]:
        if index == 1:
            return True, 'initial'
        if self.name == 'full':
            return True, 'full'
        if self.name == 'fixed':
            return (refresh_age >= self.interval,
                    'interval' if refresh_age >= self.interval else 'skip')
        if refresh_age >= self.max_refresh:
            return True, 'max_refresh'
        if self.name in {'frame_diff', 'predictive'} and novelty >= self.novelty_threshold:
            return True, 'novelty'
        if self.name in {'uncertainty', 'predictive'} and uncertainty >= self.uncertainty_threshold:
            return True, 'uncertainty'
        return False, 'skip'


def novelty_score(previous: np.ndarray | None, current: np.ndarray,
                  compensate_camera: bool = False) -> tuple[float, float, bool]:
    """A cheap score from present/past pixels, never annotation or future frames.

    Camera compensation is an experimental ablation. It is not reliably estimated
    when too few background features exist or foreground motion dominates.
    """
    start = perf_counter()
    if previous is None:
        return 0.0, 0.0, False
    w, h = 160, 90
    a = cv2.resize(cv2.cvtColor(previous, cv2.COLOR_BGR2GRAY), (w, h))
    b = cv2.resize(cv2.cvtColor(current, cv2.COLOR_BGR2GRAY), (w, h))
    applied = False
    if compensate_camera:
        corners = cv2.goodFeaturesToTrack(a, maxCorners=96, qualityLevel=.02, minDistance=5)
        if corners is not None and len(corners) >= 6:
            nxt, valid, _ = cv2.calcOpticalFlowPyrLK(a, b, corners, None)
            if nxt is not None and valid is not None and np.count_nonzero(valid) >= 6:
                valid = valid.reshape(-1).astype(bool)
                mat, inliers = cv2.estimateAffinePartial2D(corners[valid], nxt[valid],
                                                            method=cv2.RANSAC)
                if mat is not None and inliers is not None and inliers.sum() >= 6:
                    a = cv2.warpAffine(a, mat, (w, h), flags=cv2.INTER_LINEAR)
                    applied = True
    score = float(np.mean(cv2.absdiff(a, b))) / 255.0
    return score, (perf_counter() - start) * 1000, applied
