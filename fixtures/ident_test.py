"""Check the inverse control independently of any learned model or study bank."""
import csv
from pathlib import Path
import unittest

import numpy as np

from dynamics import simulate
from ident_check import collision
from ident_inverse import independent, predict
from panels import ACTIONS, PANELS, SOURCE

ROOT = Path(__file__).parent / 'ident_results'


def read(name):
    with (ROOT / (name + '.csv')).open() as f:
        return list(csv.DictReader(f))


class PhysicalInverseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        m = np.array([.60, .75, 1.25, 1.40])[:, None, None]
        k = np.array([130., 310.])[:, None]
        law = np.arange(4)[:, None, None]
        body = simulate(m, 200., .16, SOURCE, law)
        material = simulate(1., k, .20, SOURCE, law)
        cls.h = np.concatenate((body, material), axis=1)
        cls.truth = simulate(m, k, .20, ACTIONS, law)

    def test_grid_closure_and_batch_invariance(self):
        for levels in (None, np.arange(4)):
            actual = predict(self.h, levels)
            np.testing.assert_allclose(actual, self.truth, atol=1e-10, rtol=0.)
        opposite = predict(self.h[::-1, [0, 2, 1]])
        np.testing.assert_allclose(opposite, self.truth[::-1, ::-1], atol=1e-10, rtol=0.)
        single = predict(self.h[2:3])
        np.testing.assert_allclose(single, self.truth[2:3], atol=1e-10, rtol=0.)

    def test_partner_isolation(self):
        for slot in (1, 2):
            changed = self.h.copy()
            changed[:, slot] = 100. * changed[::-1, slot]
            other = 2 - slot
            np.testing.assert_array_equal(independent(changed)[:, other], independent(self.h)[:, other])

    def test_visibility(self):
        for mode, mask in [('weak', np.s_[:, :, 1, :]), ('early', np.s_[:, :, :, 3:])]:
            altered = self.h.copy()
            altered[mask] = np.nan
            np.testing.assert_array_equal(predict(self.h, window=mode), predict(altered, window=mode))
            with self.assertRaises(ValueError):
                predict(altered)
        with self.assertRaises(ValueError):
            predict(self.h[:, 1:])
        with self.assertRaises(ValueError):
            predict(self.h, np.array([1, 2, 3, 4]))

    def test_paired_bound(self):
        two = list(collision())
        self.assertEqual(len(two), 3)
        self.assertEqual(two[0]['min_rmse_mm'], 0.)
        self.assertGreater(two[-1]['min_rmse_mm'], .1)
        rows = read('paired')
        self.assertEqual(len(rows), 384)
        for dt in ('2', '0.25'):
            panel = [r for r in rows if r['dt_ms'] == dt]
            self.assertEqual({int(r['family']) for r in panel}, set(range(192)))
            for r in panel:
                self.assertEqual(float(r['max_weak_diff_mm']), 0.)
                self.assertGreater(float(r['max_strong_diff_mm']), 0.)
                gap = np.array([float(r['delta_' + speed + '_mm']) for speed in ('024', '042', '060')])
                np.testing.assert_allclose(float(r['pair_bound_mm2']), np.mean((gap / 2)**2), rtol=1e-8)

    def test_pooled_summary(self):
        summary = read('summary')
        for panel in PANELS:
            rows = read(panel)
            self.assertEqual(len(rows), 192 * 6)
            for s in summary:
                if s['panel'] != panel:
                    continue
                chosen = [r for r in rows if (r['window'], r['access']) == (s['window'], s['access'])]
                g = s['group']
                if g.startswith('level'):
                    chosen = [r for r in chosen if 'level' + r['level'] == g]
                elif g != 'all':
                    chosen = [r for r in chosen if (int(r['family']) < 96) == (g == 'first')]
                self.assertEqual(len(chosen), int(s['n']))
                self.assertEqual(sum(r['level'] == r['selected'] for r in chosen), int(s['correct_law']))
                for field in ('zero', 'path', 'effect'):
                    pooled = np.sqrt(np.mean([float(r[field + '_mse_mm2']) for r in chosen]))
                    np.testing.assert_allclose(pooled, float(s[field + '_rmse_mm']), rtol=1e-8)
