"""Audit the crossed template forecast, held observations and all error summaries."""
import csv
from itertools import product
import math
from pathlib import Path
import unittest

import numpy as np

from body_forecast import ACTIONS,SEEDS,STEPS,METHODS,assemble,forecast

HERE=Path(__file__).resolve().parent/'body_forecast'


def rows(name):
    with (HERE/name).open() as f:
        return list(csv.DictReader(f))


class ForecastTests(unittest.TestCase):
    def test_linear_and_flat(self):
        zero = np.zeros((10,14))
        unit = np.ones_like(zero)
        base = np.arange(14.)
        for ratio in (-1.,.5,2.):
            pred,u,v,du,dv = forecast(ratio*unit,zero,unit,base,base+2)
            self.assertEqual((u,v,du,dv),(ratio,ratio,0,0))
            for k in ('posture','history'):
                np.testing.assert_array_equal(pred[k],base+2*ratio)
        self.assertEqual(forecast(unit,zero,zero,base,base+2)[1:],(.5,.5,1,1))
        with self.assertRaises(ValueError):
            forecast(unit[:-1],zero,unit,base,base+2)

    def test_target_inaccessible(self):
        s,r,t=SEEDS
        data = {k:np.full((121,20),i+1.) for i,k in
                enumerate(product(SEEDS,(0,35,95),ACTIONS,STEPS))}
        key = (5,2,35,95,2.5,1.25,s,r,t,200)
        prior = [a.copy() for a in assemble(data,key)]
        for (seed,m,a,h),trace in data.items():
            trace[0] = np.nan
            trace[11:] = np.nan
            trace[:,:6] = np.nan
            if (m==35 and a==2) or seed==t or h==1.25:
                trace[:] = np.nan
        for expected,actual in zip(prior,assemble(data,key),strict=True):
            np.testing.assert_array_equal(expected,actual)

    def test_scores(self):
        detail = rows('errors_mrad2.csv')
        aggregate = rows('rmse_mrad.csv')
        self.assertEqual((len(detail),len(aggregate)),(96,8))
        for r in detail:
            self.assertNotEqual(r['payload_g'],r['calibration_g'])
            self.assertNotEqual(r['source'],r['target'])
            self.assertNotEqual(r['reference_ms'],r['test_ms'])
            self.assertEqual({int(r[k+'_seed']) for k in ('observed','template','test')},set(SEEDS))
            self.assertEqual(int(r['flat_history'])+int(r['flat_posture']),0)
        for group in aggregate:
            trials = [r for r in detail if all(r[k]==group[k] for k in ('source','payload_g','ms'))]
            self.assertEqual(len(trials),12)
            for k in METHODS:
                self.assertAlmostEqual(math.sqrt(sum(float(r[k]) for r in trials)/12),float(group[k]),7)
        for k in ('posture_pass','history_pass'):
            for ms,expected in [('200',2),('400',0)]:
                self.assertEqual(sum(int(g[k]) for g in aggregate if g['ms']==ms),expected)
