"""Compare recorded FP32 eager and compiled runs with and without compact transfer on identical skips."""

import csv
from pathlib import Path
from statistics import mean

base = Path(__file__).resolve().parents[1]
with (base.parent / "results" / "frames.csv").open() as f:
    rows = {
        (r["variant"], r["policy"], int(r["batch"]), int(r["frame_index"])): r
        for r in csv.DictReader(f)
        if r["variant"] in ("Base", "B", "C", "BC")
    }


def pairs():
    output = []
    for t in range(1, 181):
        calls = {
            (rows[v, "predictive", b, t]["action"], rows[v, "predictive", b, t]["reason"])
            for b in (1, 2, 3)
            for v in ("Base", "B", "C", "BC")
        }
        assert len(calls) == 1
        if calls.pop()[0] == "1":
            continue
        counts = {
            int(rows[v, "predictive", b, t - 1]["objects"])
            for b in (1, 2, 3)
            for v in ("Base", "B", "C", "BC")
        }
        assert len(counts) == 1
        rec = {"frame": t, "prior_boxes": counts.pop()}
        for v in ("Base", "B", "C", "BC"):
            diff = [
                float(rows[v, "predictive", b, t]["latency_ms"])
                - float(rows[v, "full", b, t]["latency_ms"])
                for b in (1, 2, 3)
            ]
            for b, x in enumerate(diff, 1):
                rec[f"{v}_gap_ms_batch{b}"] = x
            rec[v + "_faster_batches"] = sum(x < 0 for x in diff)
            assert all(x != 0 for x in diff)
        output.append(rec)
    assert len(output) == 120
    return output


if __name__ == "__main__":
    p = pairs()
    with (base.parent / "results" / "matched_skips.csv").open("w", newline="") as f:
        dump = csv.DictWriter(f, fieldnames=list(p[0]))
        dump.writeheader()
        dump.writerows(p)
    for v in ("Base", "B", "C", "BC"):
        print(
            v,
            "faster in 0, 1, 2 or 3 batches:",
            [sum(x[v + "_faster_batches"] == b for x in p) for b in range(4)],
        )
    for n in sorted({x["prior_boxes"] for x in p}):
        sub = [x for x in p if x["prior_boxes"] == n]
        print(
            "prior boxes",
            n,
            "source frames",
            len(sub),
            "mean gaps in ms (Base, B, C, BC)",
            [
                round(mean(i[f"{v}_gap_ms_batch{b}"] for i in sub for b in [1, 2, 3]), 3)
                for v in ("Base", "B", "C", "BC")
            ],
        )
