"""Check the solo decision without reading any video or GPU data."""

import sys
from pathlib import Path
from unittest.mock import patch

import pytest

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1]), *sys.path]):
    from study import solo


def rows(finalist=None):
    items = []
    for block, variant, policy in sorted(solo.expected(finalist)):
        group = "heldout" if block in ("heldout", "paced") else "development"
        items.append(
            dict(
                dict.fromkeys(solo.QUALITY, "0.7"),
                group=group,
                input_hash=group,
                operator="Bo",
                run_id=str(len(items)),
                block=block,
                variant=variant,
                policy=policy,
                gpu_uuid="device",
                checkpoint_hash="model",
                git_commit="revision",
                frames="180",
                repeat="1",
                new_objects_never_confirmed="2",
                mean_latency_ms="9",
                p95_latency_ms={"B": "11", "C": "10"}.get(block, "13"),
                paced_deadline_miss_fraction="0.1" if block == "paced" else "",
            )
        )
    return items


def pred(data, block):
    return next(d for d in data if d["policy"] == "predictive" and d["block"] == block)


def test_solo_full_pass():
    dev, complete = rows(), rows("C")
    assert (len(dev), len(complete)) == (37, 46)
    solo.verify(dev)
    solo.verify(complete, "C")
    assert solo.select(dev)["variant"] == "C"
    for row in complete:
        if row["group"] == "heldout":
            row["p95_latency_ms"] = ""
    assert solo.select(dev) == solo.select(complete)


@pytest.mark.parametrize(
    "field,value",
    [
        ("gt_f1_pilot", "0.65"),
        ("gt_recall_pilot", "0.65"),
        ("new_objects_never_confirmed", "3"),
        ("new_objects_confirmed_recall_3f", ""),
        ("new_objects_confirmed_recall_3f", "0.5"),
    ],
)
def test_quality_guard(field, value):
    data = rows()
    pred(data, "C")[field] = value
    assert solo.select(data)["variant"] == "B"
    pred(data, "B")[field] = value
    assert solo.select(data)["diagnostic_fallback"]


def test_ties_and_no_gain():
    data = rows()
    pred(data, "B")[solo.P95] = pred(data, "C")[solo.P95] = "14"
    assert solo.select(data)["variant"] == "B"
    assert not solo.select(data)["p95_lower_on_development"]
    pred(data, "C")[solo.MEAN] = "8"
    assert solo.select(data)["variant"] == "C"


def test_invalid_sessions():
    for key, bad in [
        ("gpu_uuid", "other"),
        ("repeat", "2"),
        ("frames", "8"),
        ("input_hash", "other"),
        ("run_id", ""),
        ("operator", "other"),
    ]:
        data = rows()
        data[0][key] = bad
        with pytest.raises(ValueError):
            solo.verify(data)
    wrong = rows("B")
    with pytest.raises(ValueError):
        solo.verify(wrong, "C")
    with pytest.raises(ValueError):
        solo.verify(wrong[1:], "B")
    wrong[-1] = wrong[0]
    with pytest.raises(ValueError):
        solo.verify(wrong, "B")
