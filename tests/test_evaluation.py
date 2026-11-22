from pathlib import Path
from blink.types import Annotation, Box, Detection, Frame
from blink.evaluation import evaluate_sequence, aggregate_evaluations


def test_never_detected_event_is_a_miss():
    a = Annotation(1, 11, Detection(Box(5,5,25,25),4))
    b = Annotation(2, 11, Detection(Box(5,5,25,25),4))
    frames = [Frame('seq',1,Path('1.jpg'),(a,)), Frame('seq',2,Path('2.jpg'),(b,))]
    result = evaluate_sequence(frames, {}, (4,))
    assert result['events']['eligible'] == 1
    assert result['events']['never_detected'] == 1
    assert result['events']['event_recall_3f'] is None
    assert result['events']['right_censored_3f'] == 1
    assert result['recall'] == 0


def test_event_delay_first_hit_and_aggregation():
    frames=[]
    for i in range(1,5):
        ann=Annotation(i,5,Detection(Box(5,5,25,25),4))
        frames.append(Frame('seq',i,Path(str(i)),(ann,)))
    outputs={3:[Detection(Box(5,5,25,25),4)],4:[Detection(Box(5,5,25,25),4)]}
    result = evaluate_sequence(frames, outputs, (4,))
    assert result['events']['mean_detected_delay_frames'] == 2
    assert result['events']['event_recall_1f'] == 0
    assert result['events']['event_recall_3f'] == 1
    assert aggregate_evaluations([result])['events']['detected'] == 1


def test_new_entrant_requires_fresh_detector_evidence_for_confirmed_discovery():
    box = Box(10, 10, 20, 20)
    old = Box(100, 100, 120, 120)
    frames = []
    for i in range(1, 9):
        labels = [Annotation(i, 1, Detection(old, 4))]
        if i >= 4:
            labels.append(Annotation(i, 2, Detection(box, 4)))
        frames.append(Frame('seq', i, Path(str(i)), tuple(labels)))
    outputs = {4: [Detection(box, 4, track_id=1, source='predicted')],
               7: [Detection(box, 4, track_id=2, source='detector')]}
    result = evaluate_sequence(frames, outputs, (4,))
    entry = result['objects'][1]
    assert entry['first_output_frame'] == 4
    assert entry['first_detector_frame'] == 7
    assert not entry['present_at_clip_start']
    assert result['objects'][0]['present_at_clip_start']
    assert result['events']['entrants']['output']['event_recall_1f'] == 1
    assert result['events']['entrants']['detector_confirmed']['event_recall_1f'] == 0
    assert result['events']['entrants']['detector_confirmed']['event_recall_3f'] == 1
    assert result['events']['entrants']['output']['eligible_5f'] == 0


def test_full_coverage_ignored_and_match_has_priority():
    ignored = Annotation(1, -1, Detection(Box(0, 0, 100, 100), 0), score=0)
    correct = Annotation(1, 1, Detection(Box(20, 20, 30, 30), 4))
    frame = Frame('q', 1, Path('1'), (ignored, correct))
    extra = Detection(Box(50, 50, 60, 60), 4)
    outside = Detection(Box(99, 99, 109, 109), 4)
    result = evaluate_sequence([frame], {1: [correct.detection, extra, outside]}, (4,))
    assert result['per_frame'] == [
        {'frame': 1, 'tp': 1, 'fp': 1, 'fn': 0, 'ignored_predictions': 1}]


def test_ambiguous_boxes_maximize_valid_same_class_matches():
    def det(x, label=4):
        return Detection(Box(x, 1, x + 10, 11), label)

    # The first prediction overlaps both cars; the second can only match car 1.
    labels = (Annotation(1, 1, det(10)), Annotation(1, 2, det(14)))
    output = [det(11), det(8), det(14, 9)]
    result = evaluate_sequence([Frame('seq', 1, Path('f'), labels)], {1: output}, (4, 9))
    assert (result['tp'], result['fp'], result['fn']) == (2, 1, 0)


def test_clip_edge_horizon_denominators_are_policy_independent_and_pool_by_object():
    box = Detection(Box(5, 5, 10, 10), 4)
    frames = [Frame('seq', i, Path(str(i)),
                    tuple(Annotation(i, n, box) for n in ([1] if i < 104 else [1, 2])))
              for i in range(101, 106)]
    early = evaluate_sequence(frames, {104: [box, box]}, (4,))
    missed = evaluate_sequence(frames, {}, (4,))
    assert early['objects'][0]['first_appearance_frame'] == 101
    assert early['events']['eligible_3f'] == missed['events']['eligible_3f'] == 1
    assert early['events']['right_censored_3f'] == 1
    combined = aggregate_evaluations([early, missed])
    assert combined['events']['eligible'] == 4
    assert combined['events']['event_recall_3f'] == 0.5
    assert combined['events']['entrants']['detector_confirmed']['event_recall_3f'] is None


def test_empty_scoring_window():
    result = evaluate_sequence([], {}, (4,))
    assert result['events']['eligible'] == 0
    assert result['events']['event_recall_0f'] is None
    assert result['events']['detector_confirmed']['mean_detected_delay_frames'] is None
