from itertools import product
from math import exp
import unittest

from hidden_state import (ACTIONS, FORCES, GAP, LINKS, REST, balance, history,
                          independent_root, predict, trace_state)


class AnalyticalTests(unittest.TestCase):
    def test_equal_short_histories_different_internal_state(self):
        a,b = map(history,REST)
        self.assertEqual(a[-5:],b[-5:])
        self.assertNotEqual(a[-20:],b[-20:])
        for rest in REST:
            self.assertAlmostEqual(trace_state(history(rest)),5*(1-exp(-.5))*exp(-rest/800))

    def test_mechanics(self):
        for f,a,t,m,g in product(FORCES,ACTIONS,REST,[0,1],[0,1]):
            r = trace_state(history(t))
            x = balance(f*a,r,m,g)
            self.assertAlmostEqual(x,independent_root(f*a,t,m,g))
            if not m:
                self.assertEqual(x,balance(f*a,0.,m,g))
            if m and g:
                self.assertEqual(x>GAP, f*a==18.)

    def test_partial_identification(self):
        for f,a,g in product(FORCES,ACTIONS,[0,1]):
            y = [independent_root(f*a,t,True,g) for t in REST]
            mid = sum(y)/2
            for s in REST:
                self.assertAlmostEqual(predict(history(s),5,LINKS['linked'],f*a,True,g),mid)
                self.assertAlmostEqual(predict(history(s),70,LINKS['independent'],f*a,True,g),mid)
                self.assertAlmostEqual(predict(history(s),20,LINKS['linked'],f*a,True,g),
                                       y[REST.index(s)])
                self.assertAlmostEqual(predict(history(s),20,LINKS['reversed'],f*a,True,g),
                                       y[1-REST.index(s)])


class FixtureTests(unittest.TestCase):
    def test_strict_spread(self):
        import numpy as np
        from ladder_audit import compare
        for a,b,ok in [([1,1,1],[0,0,0],1), ([0,0,0],[1,1,1],1),
                       ([1,2,1],[0,0,0],0), ([1,-1,1],[0,0,0],0),
                       ([1,0,1],[0,0,0],0), ([0,0,0],[0,0,0],0)]:
            self.assertEqual(compare(np.array([a,b]))['resolved'],ok)

    def test_travel_only(self):
        import numpy as np
        from ladder_audit import credit
        clip = np.array([0.,1.])
        ref = np.array([[0.,1.],[0.,-1.]])
        self.assertEqual(credit(clip,ref,0),1.)
        self.assertEqual(credit(clip,ref,1),0.)
        self.assertEqual(credit(clip*0,ref,1),.5)

    def test_null_and_positive_fixture(self):
        import numpy as np
        from ladder_audit import CELLS,LOADS,RESTS,STEPS,analyse,summarize
        signals,times = {},{}
        for c,m,r,h in product(CELLS,LOADS,RESTS,STEPS):
            k = (*c,m,r,h)
            y = np.zeros(31)
            if c[1]=='memory':
                y[2:]=1. if r==100 else -1.
            signals[k],times[k]=y,30.
        effects,scores=analyse(signals,times)
        self.assertEqual((len(effects),len(scores)),(240,1440))
        for row in summarize(effects,scores):
            signal = row['material']=='memory' and row['ms']>20
            self.assertEqual(row['accuracy_pct'],100 if signal else 50)
            self.assertEqual(row['resolved'],12 if signal else 0)

    def test_wrong_version(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from ladder_audit import load
        with TemporaryDirectory() as d:
            p=Path(d)
            (p/'runs.csv').write_text('invalid data')
            with self.assertRaises(ValueError):
                load(p)
