import csv
from pathlib import Path
import unittest

import numpy as np
from scipy.special import ndtr
from score_pairs import bayes_rmse, distances, metrics
from search import (PACKETS, PARAMS, detect, grid, nearest, originals, references,
                    residual, select, traces)
from check_pairs import posterior_log_rmse

ROOT = Path(__file__).resolve().parent


def rows(name):
    with (ROOT/'results'/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))


class SourceAndBoundTests(unittest.TestCase):
    def test_distance_counts_body_once(self):
        joint, calls = distances(np.array([[9., 16., 0.]]))
        np.testing.assert_array_equal(joint, [5.])
        np.testing.assert_array_equal(calls, [[5., 3.]])
        d, _, gap, error, bound = metrics(np.zeros((1, 3)), np.array([[-2., 4.]]),
                                         np.array([[0., -4.]]))
        self.assertEqual(error[0], .5)
        np.testing.assert_allclose(np.exp(bound), gap/2)
        for v in (0., .1, 1.2, 4., 7.):
            r = np.exp(posterior_log_rmse(v, 2.))
            self.assertAlmostEqual(r, bayes_rmse(v, 2.), places=10)
            self.assertGreaterEqual(r+1e-12, 2*np.sqrt(ndtr(-v/2)/2))

    def test_ties_and_cutoff(self):
        idx, loss = nearest(np.array([[1., 0.]]), np.array([[2.,0.],[0.,0.]]))
        self.assertEqual(idx[0], 0)
        self.assertEqual(loss[0], 1.)
        m, plates = grid()
        self.assertEqual((len(m), len(plates)), (181, 2025))
        banks = (np.zeros((len(m),2,25)), np.zeros((len(plates),2,25)))
        p = originals()[:3]
        packet = np.zeros((3,3,2,25))
        other = packet.copy()
        other[..., 2:] = 1e3
        chosen, costs = select(packet, other, p, (banks,banks), 'both', 40, 'all')
        np.testing.assert_array_equal(chosen,p)
        np.testing.assert_array_equal(costs['best'],0.)
        x = packet[:, :2].copy()
        x[:, :, 1, 2] = 100
        self.assertFalse(detect(x, 40)[0].any())
        self.assertTrue(detect(x, 60)[0].all())
        with self.assertRaises(ValueError):
            detect(packet, 40)

    def test_independent_minimum(self):
        # Reconstruct the primary example directly, without cdist or select().
        p = originals()[[296]]
        world = traces(p, 'plain', 0, .001)[0, :, :, :2]
        m, plates = grid()
        body, surfaces = references(m, plates, 'plain', 1, .001)
        fixed = traces(p, 'plain', 1, .001)[0]
        q, total = [], 0.
        for i, bank in enumerate((body, surfaces, surfaces)):
            err = ((np.concatenate([fixed[i:i+1],bank])[:,:,:2]-world[i])**2).sum((1,2))
            best = err.argmin()
            self.assertGreater(best, 0)
            q.extend([m[best-1]] if i==0 else plates[best-1])
            total += err[best]
        w, = [r for r in rows('witnesses') if r['family']=='296' and r['domain']=='all'
              and r['dt_ms']=='1' and r['ms']=='40' and r['speeds']=='both'
              and r['origin']=='0' and r['mode']=='plain']
        np.testing.assert_allclose(q,[float(w[k]) for k in PARAMS])
        self.assertAlmostEqual(np.sqrt(total)/.05, float(w['joint_sd']), places=10)
        z = traces(np.asarray([q]),'plain',1,.001)[0,:,:,:2]
        np.testing.assert_allclose(residual(world), 0., atol=1e-10)
        self.assertLessEqual(np.linalg.norm(residual(z)), np.sqrt(total)/.05)

    def test_every_registered_cell(self):
        s = rows('summary')
        self.assertEqual(len(s), 5*2*len(PACKETS)*2*2)
        self.assertEqual(len({tuple(list(r.values())[:7]) for r in s}),len(s))
        self.assertEqual(len(rows('witnesses')),len(s))
        for r in s:
            self.assertEqual(r['families'],'192')
            self.assertLessEqual(float(r['min_joint_sd']),float(r['fixed_min_sd']))
            self.assertLessEqual(float(r['min_joint_sd']),float(r['grid_min_sd']))
            if r['ms']=='20' or r['speeds']=='weak':
                self.assertEqual(int(r['ambiguous']),192)
                self.assertEqual(float(r['median_joint_sd']),0.)
            if r['projection_min_sd']:
                self.assertLessEqual(float(r['projection_min_sd']),float(r['min_joint_sd']))
        audit = rows('sensitivity')
        self.assertEqual(len(audit),160)
        self.assertEqual(sum(int(r['different_error']) for r in audit),0)
        self.assertEqual(sum(int(r['different_gap']) for r in audit),len(rows('disagreements')))

    def test_independent_clock(self):
        baseline = rows('refinement')
        self.assertEqual(len(baseline),6)
        self.assertFalse(any(int(r['flag']) for r in baseline))
        for r in baseline:
            c, = [z for z in rows('fixed_pairs') if z['ms']=='40' and
                  all(r[k]==z[k] for k in ('speeds','domain','family'))]
            for field in ('origin_mm','match_mm','bayes_mm'):
                self.assertLess(abs(float(c[field])-float(r[field])),.01)
            self.assertEqual(float(c['log10_error'])>=-1,float(r['error'])>=.1)

    def test_noise_and_null(self):
        det = rows('detector')
        self.assertEqual(len(det),200)
        for r in det:
            if r['ms']=='20' and r['origin']=='1':
                null, = [z for z in det if z['origin']=='0' and
                         all(z[k]==r[k] for k in ('mode','ms','block','support'))]
                self.assertEqual(null['detections'],r['detections'])
        for r in rows('power'):
            if r['ms']=='20':
                self.assertAlmostEqual(float(r['min_power']),.01)


if __name__ == '__main__':
    unittest.main()
