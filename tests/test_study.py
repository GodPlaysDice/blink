"""Exercise one-pass analysis and the tracking ledger without a GPU or network."""

import csv
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import MagicMock, patch

# The standalone study scripts live in the checkout, outside the installed package.
with patch.object(sys, 'path', [str(Path(__file__).resolve().parents[1]), *sys.path]):
    from study import paired, track


def heldout_rows():
    rows = []
    for variant, times in [('baseline', (19, 6, 8)), ('B', (15, 5, 7))]:
        for policy, calls, latency in zip(('full', 'fixed', 'predictive'), (180, 45, 40), times):
            rows.append(dict(
                dict.fromkeys(paired.METRICS), run_id=str(len(rows)), variant=variant,
                group='heldout', block='heldout', repeat=1, frames=180, policy=policy,
                gpu_uuid='test', git_commit='test', input_hash='clip', checkpoint_hash='model',
                detector_name='fixture', precision='fp32', backbone='eager',
                upload='uint8' if variant == 'B' else 'fp32', paced_deadline_miss_fraction=None,
                interval=4, max_refresh=12, novelty_threshold=.04, uncertainty_threshold=.6,
                compensate_camera=False, detector_calls=calls, calls_fraction=calls / 180,
                gpu_detector_ms_per_frame=2.1 if policy == 'predictive' else 2,
                p95_latency_ms=latency,
            ))
    return rows


class TestStudy(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)

    def summarize(self, rows):
        with (self.folder / 'verified.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        paired.summarize(self.folder)

    def test_signed_contrasts(self):
        self.summarize(heldout_rows()[::-1])
        with (self.folder / 'contrasts.csv').open(newline='') as stream:
            results = list(csv.DictReader(stream))
        self.assertEqual(len(results), 8)
        delta = {r['contrast']: float(r['delta_p95_latency_ms']) for r in results}
        self.assertEqual(delta['baseline | predictive - full'], -11)
        self.assertEqual(delta['predictive | B - baseline'], -1)
        self.assertEqual(delta['interaction | (B - baseline) predictive minus (B - baseline) full'], 3)
        self.assertTrue(all(r['delta_gpu_joules_per_frame'] == '' for r in results))
        self.assertFalse((self.folder / 'contrast_medians.csv').exists())

    def test_invalid_receipts(self):
        for field, value in [('run_id', '0'), ('policy', 'fixed'), ('repeat', 2)]:
            with self.subTest(field=field):
                rows = heldout_rows()
                rows[-1][field] = value
                with self.assertRaises(ValueError):
                    self.summarize(rows)
                self.assertFalse((self.folder / 'contrasts.csv').exists())

    def sync_twice(self, resumed):
        sdk = MagicMock()
        run = sdk.init.return_value.__enter__.return_value
        run.resumed, run.step = resumed, int(resumed)
        config = dict(operator='Alex', gpu='test', phase='development',
                      policy='full', setting='baseline')
        record = dict(id='a' * 32, name='fixture', config=config, metrics={'detector_calls': 180})
        for _ in range(2):
            track.sync(self.folder, 'team', 'test', 'online', [record], sdk)
        sdk.init.assert_called_once()
        self.assertEqual(sdk.init.call_args.kwargs['id'], record['id'])
        self.assertEqual(sdk.init.call_args.kwargs['resume'], 'allow')
        run.summary.update.assert_called_once_with(record['metrics'])
        return run

    def test_tracking_retry_logs_once(self):
        run = self.sync_twice(resumed=False)
        run.log.assert_called_once_with({'detector_calls': 180}, step=0)

    def test_remote_run_already_has_its_step(self):
        run = self.sync_twice(resumed=True)
        run.log.assert_not_called()
