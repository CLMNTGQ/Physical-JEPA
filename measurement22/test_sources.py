import csv
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
from audit_sources import CUTOFFS, KY, ROLES, run, summarize


ROOT = Path(__file__).resolve().parent


class SourceChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (ROOT / 'sources.csv').open() as f:
            cls.rows = list(csv.DictReader(f))

    def test_reconstruct(self):
        with tempfile.TemporaryDirectory() as work:
            fresh = Path(work) / 'sources.csv'
            run(fresh)
            self.assertEqual(fresh.read_bytes(), (ROOT / 'sources.csv').read_bytes())

    def test_complete_table(self):
        keys = {(r['mode'], r['role'], float(r['speed_m_s']), int(r['through_ms'])) for r in self.rows}
        self.assertEqual(len(keys), len(self.rows))
        self.assertEqual(keys, {(m, r, v, t) for m in KY for r in ROLES
                                for v in (.15, .50) for t in CUTOFFS})
        for row in self.rows:
            self.assertEqual(int(row['families']), 384)
            fast = float(row['speed_m_s']) == .5 and int(row['through_ms']) >= 40
            for dt in (1, 2):
                self.assertEqual(int(row[f'separated_{dt}ms']), 384 if fast else 0)
            for field in ('max_path_drift_mm', 'max_shift_drift_mm'):
                self.assertLess(float(row[field]), .01)

    def test_source_boundary(self):
        # Change B only at 60 ms. A forecasts cannot see B, nor may earlier readings change.
        x = np.zeros((2, 1, 3, 2, 25))
        x[1, 0, 2, 1, 2] = .25
        for row in summarize('plain', x, x):
            hit = (row['role'] in ('body_B', 'plate_B') and
                   row['through_ms'] >= 60 and row['speed_m_s'] == .5)
            self.assertEqual(row['min_distance_sd'], 5. if hit else 0.)

    def test_archive_and_error(self):
        expected = {'plain': 6.630, 'locked': 4.118, 'low': 4.407, 'mobile': 4.385, 'high': 4.311}
        rows = [r for r in self.rows if float(r['speed_m_s']) == .5]
        for mode, value in expected.items():
            peak = min(float(r['min_peak_2ms_mm']) for r in rows
                       if r['mode'] == mode and int(r['through_ms']) == 500)
            self.assertEqual(round(peak, 3), value)
        distance = min(float(r['min_distance_sd']) for r in rows
                       if r['role'] in ('body_A', 'body_B') and int(r['through_ms']) == 40)
        self.assertAlmostEqual(.5 * math.erfc(distance / math.sqrt(8)), .10073728, places=7)
