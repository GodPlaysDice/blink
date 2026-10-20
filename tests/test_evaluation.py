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
    assert result['events']['event_recall_3f'] == 0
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
