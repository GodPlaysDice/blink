# Pilot scoring

Use `blink rescore RUN --data VISDRONE_ROOT` to verify a completed run on a second machine. It checks the fingerprints of the selected images and annotations, then reads the full-precision boxes and their origins from `frames.jsonl`. It recomputes the aggregate, per-sequence, per-frame, and per-object results without loading a detector.

### Per-frame quality

The pilot evaluates the classes recorded under `scoring.classes` in `metrics.json`. Within a frame, a prediction can match one annotated object of the same class when their intersection over union meets the configured threshold. Assignment maximizes the number of valid matches. Higher-confidence predictions are considered first, with higher-overlap matches explored first. Unmatched eligible annotations count as false negatives. An unmatched prediction counts as a false positive unless at least half its area lies inside one ignored annotation. Valid matches take priority over ignored regions. Aggregate precision, recall and F1 pool counts over frames.

### New-object discovery

Per-object records are keyed by sequence, class and annotated object ID. Two clocks start on the first eligible annotation in the sampled clip.

| Event | Meaning |
|---|---|
| `first_output_frame` | First matching emitted box, including a propagated track |
| `first_detector_frame` | First matching box produced by an actual detector call |
| `present_at_clip_start` | The object was already visible on the first scored frame. Its true entry may predate the clip. |
| `followup_frames` | Number of source frame intervals from first eligible appearance to the end of the clip |

For example, a car first appears on frame 4, overlaps a propagated track on frame 4, and receives its first detector match on frame 7. Its output delay is zero frames and its detector-confirmed delay is three. A missing match is stored as `null`. Per-frame quality includes eligible boxes without a track ID, while per-object statistics require an ID.

Use `quality.events.entrants.detector_confirmed` for fresh discoveries of objects first seen after the initial frame. `quality.events` includes initial objects and uses first matching output. Mean and p95 delay describe only objects discovered in the observed window. Report the number never discovered alongside those values.

At a horizon of three frames, only arrivals with at least three subsequent frame intervals enter the denominator. The scorer applies this rule to successes and misses alike. It reports `eligible_3f`, `right_censored_3f`, and `event_recall_3f`; a denominator of zero yields `null`. Horizons 0, 1 and 5 follow the same rule. A three-frame delay converts to 0.2 seconds at the declared 15 fps. Delays in seconds use the source cadence configured for the run.

The shipped COCO configuration covers bicycle, car, truck, bus and motor. Official ten-class VisDrone AP requires the corresponding detector, annotations and official evaluator.
