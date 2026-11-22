import cv2
import numpy as np
import pytest
from blink.types import Box, Detection
from blink.geometry import iou, match_detections
from blink.tracking import SceneTracker


def test_box_geometry():
    a = Box(0,0,10,10)
    b = Box(5,5,15,15)
    assert abs(iou(a,b) - (25 / 175)) < 1e-8
    assert iou(a,a) == 1
    assert a.translate(2,-2).xywh() == (2,-2,10,10)
    assert a.clipped(5,5).xyxy() == [0,0,5,5]


def test_matching_class_aware_one_to_one():
    p = [Detection(Box(1,1,11,11),4), Detection(Box(1,1,11,11),9)]
    gt = [Detection(Box(1,1,11,11),4)]
    assert len(match_detections(p,gt)) == 1
    assert match_detections(p,gt)[0][0] == 0


def test_tracker_predicted_outputs_carry_same_track_id():
    frame = np.zeros((100,100,3), np.uint8)
    cv2.rectangle(frame,(12,20),(29,35),(0,230,0),-1)
    tracker = SceneTracker(max_age=4)
    observed = tracker.observe(frame,[Detection(Box(12,20,30,36),4)])
    assert len(observed) == 1
    predicted = tracker.predict(frame)
    assert len(predicted) == 1
    assert predicted[0].track_id == observed[0].track_id
    assert predicted[0].source == 'predicted'
    assert tracker.uncertainty > 0


@pytest.mark.parametrize('value', [float('nan'), float('inf'), -float('inf')])
def test_nonfinite_geometry_and_confidence_are_rejected(value):
    for field in range(4):
        coords = [0, 0, 10, 10]
        coords[field] = value
        with pytest.raises(ValueError, match='finite'):
            Box(*coords)
    with pytest.raises(ValueError, match='finite'):
        Detection(Box(0, 0, 10, 10), 4, score=value)


def test_textureless_track_learns_velocity_from_two_observations():
    frame = np.zeros((80, 80, 3), np.uint8)
    tracker = SceneTracker(max_age=2)
    start = Box(10, 20, 30, 35)
    observed = tracker.observe(frame, [Detection(start, 4)])[0]
    tracker.predict(frame)
    tracker.predict(frame)
    refreshed = tracker.observe(frame, [Detection(start.translate(6, -4), 4)])[0]
    assert refreshed.track_id == observed.track_id
    assert tracker.predict(frame)[0].box == start.translate(9, -6)
    assert tracker.predict(frame)[0].box == start.translate(12, -8)
    assert tracker.predict(frame) == []
