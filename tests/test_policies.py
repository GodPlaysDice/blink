import cv2
import numpy as np
import pytest
from blink.policies import Policy, novelty_score


def test_fixed_cadence_and_first_frame():
    policy = Policy('fixed', interval=4)
    assert policy.decide(1, 1, 0, 0) == (True, 'initial')
    for t in range(2, 5):
        assert policy.decide(t, t-1, 0, 0)[0] is False
    assert policy.decide(5,4,0,0) == (True,'interval')


def test_safety_refresh_precedes_all():
    for name in ('frame_diff','uncertainty','predictive'):
        p = Policy(name, max_refresh=5)
        assert p.decide(8,5,0,0) == (True, 'max_refresh')


def test_predictive_novelty_and_uncertainty():
    p = Policy('predictive', novelty_threshold=.05, uncertainty_threshold=.6)
    assert p.decide(3,2,.1,0) == (True,'novelty')
    assert p.decide(3,2,0,.7) == (True,'uncertainty')
    assert p.decide(3,2,0,0) == (False,'skip')


def test_novelty_is_only_from_images():
    a = np.zeros((90,160,3), dtype=np.uint8)
    b = a.copy()
    cv2.rectangle(b, (10,10), (30,30), (255,255,255), -1)
    zero, _, _ = novelty_score(a,a)
    delta, _, _ = novelty_score(a,b)
    assert zero == 0 and delta > 0.02


def test_invalid_policy():
    with pytest.raises(ValueError):
        Policy(name='unknown')


@pytest.mark.parametrize(('field', 'value'), [
    ('interval', 1.5), ('interval', True), ('max_refresh', 0),
    ('novelty_threshold', float('nan')), ('novelty_threshold', 1.1),
    ('uncertainty_threshold', float('inf')), ('uncertainty_threshold', -0.1),
    ('compensate_camera', 'false'),
])
def test_direct_policy_rejects_invalid_benchmark_settings(field, value):
    with pytest.raises(ValueError, match=field):
        Policy(**{field: value})
