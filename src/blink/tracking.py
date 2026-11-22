"""Lightweight LK flow + constant-velocity fallback with explicit track age."""
from __future__ import annotations
from dataclasses import dataclass
import cv2
import numpy as np
from .geometry import match_detections
from .types import Detection


@dataclass
class _Track:
    detection: Detection
    observed_center: tuple[float, float]
    vx: float = 0.0
    vy: float = 0.0
    age: int = 0
    error: float = 0.0


class SceneTracker:
    def __init__(self, max_age: int = 16):
        if type(max_age) is not int or max_age < 1:
            raise ValueError('max_age must be a positive integer')
        self.max_age = max_age
        self._tracks: list[_Track] = []
        self._gray: np.ndarray | None = None
        self._next_id = 1
        self._uncertainty = 0.0

    @property
    def uncertainty(self) -> float:
        return self._uncertainty

    def _grayscale(self, frame: np.ndarray) -> np.ndarray:
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    def predict(self, frame: np.ndarray) -> list[Detection]:
        current = self._grayscale(frame)
        previous = self._gray
        height, width = current.shape
        predicted = []
        for track in self._tracks:
            shift_x, shift_y = track.vx, track.vy
            err = track.error + 0.10
            b = track.detection.box
            if previous is not None:
                x1, y1, x2, y2 = [int(v) for v in (b.x1, b.y1, b.x2, b.y2)]
                x1, x2 = max(0, x1), min(previous.shape[1], x2)
                y1, y2 = max(0, y1), min(previous.shape[0], y2)
                if x2 - x1 >= 5 and y2 - y1 >= 5:
                    roi = previous[y1:y2, x1:x2]
                    points = cv2.goodFeaturesToTrack(roi, maxCorners=24, qualityLevel=.02,
                                                      minDistance=3)
                    if points is not None and len(points) >= 3:
                        points[:, :, 0] += x1
                        points[:, :, 1] += y1
                        nxt, st, _ = cv2.calcOpticalFlowPyrLK(previous, current, points,
                                                                None, winSize=(15, 15))
                        if nxt is not None and st is not None and np.count_nonzero(st) >= 3:
                            disp = (nxt - points)[st.reshape(-1) == 1].reshape(-1, 2)
                            shift_x, shift_y = [float(v) for v in np.median(disp, axis=0)]
                            err = float(np.median(np.linalg.norm(disp - np.median(disp, axis=0),
                                                                 axis=1))) / 10.0
            next_box = b.translate(shift_x, shift_y).clipped(width, height)
            if next_box is None or track.age + 1 > self.max_age:
                continue
            track.vx = shift_x
            track.vy = shift_y
            track.age += 1
            track.error = max(0.0, err)
            track.detection = Detection(next_box, track.detection.label,
                                        track.detection.score, track.detection.track_id,
                                        'predicted')
            predicted.append(track)
        self._tracks = predicted
        self._gray = current
        self._uncertainty = (max(min(1.0, t.age / self.max_age) + min(1.0, t.error)
                                 for t in predicted) if predicted else 0.0)
        return [t.detection for t in predicted]

    def observe(self, frame: np.ndarray, detections: list[Detection]) -> list[Detection]:
        current = self._grayscale(frame)
        prior = [t.detection for t in self._tracks]
        matches = match_detections(detections, prior, threshold=0.15)
        match_by_new = {pi: gi for pi, gi, _ in matches}
        updated = []
        for i, det in enumerate(detections):
            center = ((det.box.x1 + det.box.x2) / 2, (det.box.y1 + det.box.y2) / 2)
            if i in match_by_new:
                old = self._tracks[match_by_new[i]]
                track_id = old.detection.track_id
                # Age counts predictions, including the one on this refresh frame.
                elapsed = max(1, old.age)
                vx = (center[0] - old.observed_center[0]) / elapsed
                vy = (center[1] - old.observed_center[1]) / elapsed
            else:
                track_id = self._next_id
                self._next_id += 1
                vx, vy = 0.0, 0.0
            item = Detection(det.box, det.label, det.score, track_id, 'detector')
            updated.append(_Track(item, center, vx, vy))
        self._tracks = updated
        self._gray = current
        self._uncertainty = 0.0
        return [t.detection for t in updated]
