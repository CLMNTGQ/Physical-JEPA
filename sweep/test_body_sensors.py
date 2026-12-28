"""Integrity, temporal isolation and accounting checks for the body diagnostic."""
import csv
from itertools import product
from pathlib import Path
import tempfile
import unittest

import numpy as np

from body_sensors import (ACTIONS, LOADS, SEEDS, STEPS, SPLITS, TIMES, VIEWS,
                          estimate, load, pairs, score, view)


HERE = Path(__file__).resolve().parent


def read(name):
    with (HERE/'body_sensors'/name).open() as f:
        return list(csv.DictReader(f))


class BodySensorTests(unittest.TestCase):
    def test_hash_rejection(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            (folder/'body_meta.csv').write_text('unknown table')
            with self.assertRaisesRegex(ValueError, 'Unexpected evaluator'):
                load(folder)

    def test_nominal_clock_and_sensors(self):
        x = np.arange(121*20,dtype=float).reshape(121,20)
        np.testing.assert_array_equal(view(x,0,'settled'), x[0,6:])
        for ms in TIMES:
            t = ms//20
            changed = x.copy()
            changed[t+1:] = np.nan
            changed[0] = np.nan
            for group in VIEWS:
                np.testing.assert_array_equal(view(changed,ms,group), view(x,ms,group))
            np.testing.assert_array_equal(view(x,ms,'joints'), x[1:t+1,6:])
            np.testing.assert_array_equal(view(x,ms,'last'), x[t,6:])
            np.testing.assert_array_equal(view(x,ms,'change'), x[1:t+1,6:]-x[1,6:])
            np.testing.assert_array_equal(view(x,ms,'gyro'), x[1:t+1,:3])
            np.testing.assert_array_equal(view(x,ms,'accel'), x[1:t+1,3:6])
        with self.assertRaises(ValueError):
            view(x,200,'settled')

    def test_no_query_seed_or_step_overlap(self):
        for split,n in zip(SPLITS,(12,12,6),strict=True):
            folds = list(pairs(split))
            self.assertEqual(len(folds),n)
            self.assertEqual(len(set(folds)),n)
            for ref,query,src,dst in folds:
                self.assertEqual(ref==query,split=='same_seed_other_step')
                self.assertEqual(src==dst,split=='other_seed_same_step')

    def test_affine_recovery_and_extrapolation(self):
        axis = np.arange(6).reshape(2,3)
        refs = np.stack([7+axis*m for m in LOADS])
        for i,m in enumerate(LOADS):
            p, est, collapsed = estimate(refs[i],refs)
            self.assertEqual(p[i],1)
            self.assertAlmostEqual(est,m)
            self.assertEqual(collapsed,0)
        refs[1] = -100
        self.assertAlmostEqual(estimate(7+axis*35,refs)[1],35)
        self.assertAlmostEqual(estimate(7+axis*120,refs)[1],120)
        probs, est, _ = estimate(np.array([2]),np.array([[1],[3],[6]]))
        np.testing.assert_array_equal(probs,[.5,.5,0])

    def test_sensor_null_and_ties(self):
        bank = {key:np.zeros((121,20)) for key in product(SEEDS,LOADS,ACTIONS,STEPS)}
        for split in SPLITS:
            for r in score(bank,5,split,200,'joints'):
                self.assertEqual(r['credit'],1/3)
                self.assertEqual((r['tie'],r['collapsed'],r['estimate_g']),(1,1,47.5))

    def test_recorded_grid_and_summaries(self):
        rows = read('summary.csv')
        windows = [(0,'settled'), *product(TIMES,VIEWS)]
        expected = set(product(ACTIONS,SPLITS,windows))
        cases = read('cases.csv')
        self.assertEqual(len(cases),432)
        self.assertEqual(len(rows),len(expected))
        for r in rows:
            cmd, split, ms, group = int(r['command']),r['split'],int(r['ms']),r['group']
            expected.remove((cmd,split,(ms,group)))
            self.assertEqual(int(r['n']),18 if split==SPLITS[2] else 36)
            if ms<=200:
                self.assertEqual(int(r['touched_of_18']),0)
            if split != SPLITS[0] or ms not in (0,200):
                continue
            data = [x for x in cases if x['command']==r['command'] and x['group']==group]
            self.assertEqual(len(data),36)
            for x in data:
                self.assertNotEqual(x['source_ms'],x['query_ms'])
                self.assertNotEqual(x['ref_seed'],x['query_seed'])
            self.assertAlmostEqual(100*sum(float(x['credit']) for x in data)/36,
                                   float(r['accuracy_pct']),places=7)
            self.assertAlmostEqual((sum((float(x['estimate_g'])-int(x['payload_g']))**2
                                         for x in data)/36)**.5,float(r['rmse_g']),places=6)
        self.assertFalse(expected)

class CommandTests(unittest.TestCase):
    def test_independent_offset_and_additive_null(self):
        from body_command import offset_seed, transfer
        for ref, query, _, _ in pairs(SPLITS[0]):
            self.assertNotIn(offset_seed(ref,query),{ref,query})
        # Check the additive case with a disjoint seed for the unloaded offset.
        bank = {(k,m,c,h): np.full((121,20),m+1000*c,dtype=float)
                for k,m,c,h in product(SEEDS,LOADS,ACTIONS,STEPS)}
        for src,dst in ((5,2),(2,5)):
            raw = transfer(bank,src,dst,200,'last','raw')
            self.assertEqual(sum(r['credit'] for r in raw),12)
            fixed = transfer(bank,src,dst,200,'last','translated')
            self.assertEqual(fixed,transfer(bank,src,dst,200,'last','matched'))

    def test_matched_and_zero_controls(self):
        rows = read('command.csv')
        base = read('summary.csv')
        self.assertEqual(len(rows),18)
        for r in rows:
            if r['mode']=='matched' or r['ms']=='0':
                orig, = [v for v in base if v['command']==r['target'] and v['split']==SPLITS[0]
                         and v['group']==r['group'] and v['ms']==r['ms']]
                for k in ('n','accuracy_pct','rmse_g','middle_rmse_g','ties','collapsed'):
                    self.assertEqual(r[k],orig[k])
        axes = read('axes.csv')
        self.assertEqual(len(axes),18)
        for r in axes:
            self.assertEqual(r['degenerate'],'0')
            self.assertTrue(-1 <= float(r['cosine']) <= 1)
            if r['ms']=='0':
                self.assertEqual(float(r['cosine']),1)
