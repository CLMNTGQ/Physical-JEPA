"""Offline cross-checks against the archived template reader and null controls."""
import csv
from itertools import product
from pathlib import Path
import unittest

import numpy as np

from body_reference import fraction, predict

HERE = Path(__file__).resolve().parent


def read(name):
    with (HERE/name).open() as f:
        return list(csv.DictReader(f))


class BodyReferenceTests(unittest.TestCase):
    def test_linear_response(self):
        for x in (-.6,.25,2.4):
            w = fraction(1,3,1+2*x)
            self.assertAlmostEqual(w,x)
            a,b = np.array([3.,1.]),np.array([5.,-1.])
            np.testing.assert_allclose(predict(a,b,w),[3+2*x,1-2*x])
            np.testing.assert_allclose(predict(b,a,1-w),predict(a,b,w))
        with self.assertRaises(ValueError):
            fraction(1,1,1)

    def test_control_and_original_reader(self):
        original = {(r['level'],r['material'],r['ms']): r for r in read('hidden/ladder_summary.csv')}
        rows = read('body_reference.csv')
        fields = ('level','material','held_g','method','ms')
        self.assertEqual(len(rows),180)
        self.assertEqual({tuple(r[k] for k in fields) for r in rows},
                         set(product('12',('memory','elastic'),('0','35','95'),('mean','speed','mass'),
                                     ('0','20','60','120','600'))))
        for r in rows:
            self.assertEqual(r['n'],'48')
            if r['material']=='elastic' or int(r['ms'])<=20:
                self.assertEqual(float(r['accuracy_pct']),50)
                self.assertEqual(r['linked_rmse_mm'],r['mixture_rmse_mm'])
            if r['method']=='mean':
                old = original[r['level'],r['material'],r['ms']]
                self.assertAlmostEqual(float(r['accuracy_pct']),float(old['load'+r['held_g']+'_pct']))

    def test_both_extremes(self):
        end = {(r['level'],r['held_g'],r['method']):r for r in read('body_reference.csv')
               if r['material']=='memory' and r['ms']=='600'}
        for level,m in product('12',('0','95')):
            before,after = [end[level,m,k] for k in ('mean','speed')]
            self.assertEqual(float(before['accuracy_pct']),50)
            self.assertGreater(float(after['accuracy_pct']),50)
            self.assertLess(float(after['mixture_rmse_mm']),float(before['mixture_rmse_mm']))
            self.assertTrue(float(after['max_weight'])<0 if m=='0' else float(after['min_weight'])>1)
