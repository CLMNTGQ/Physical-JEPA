"""Geometry and archived-control checks independent of model inference."""
import csv
import unittest

import numpy as np

from amplitude import distance,errors,split
from common import ROOT


class AmplitudeTests(unittest.TestCase):
    def test_distance(self):
        target = np.array([3.,4.,5.])
        e = np.eye(3)
        for cols,expected in [([e[0],e[1]],25),([e[0],2*e[0]],41),([e[0]*0],50),
                              ([-e[0],e[1],e[2]],0),([target],0)]:
            self.assertAlmostEqual(distance(target,*cols),expected/3)

    def test_two_launch_broadcast(self):
        target = np.array([[0.,2.],[4.,6.]])
        self.assertAlmostEqual(distance(target,np.ones((1,2))),5.)
        zero=np.zeros((1,2))
        losses = errors(target,zero,zero,target,zero,zero)
        self.assertEqual(losses['whole_same'],0.)
        self.assertEqual(losses['whole_other'],16.)
        self.assertEqual(losses['centered_same'],losses['zero'])

    def test_reader_split(self):
        rng=np.random.default_rng(42)
        z=rng.normal(size=(2,3,4,1,8,7))
        w=rng.normal(size=(8,7))
        b,c=split(z,w)
        decoded=np.einsum('...ac,ac->...a',z,w)
        np.testing.assert_allclose(b+c,decoded[:,:,:1]-decoded,atol=1e-10)
        np.testing.assert_array_equal(b[:,:,0],0.)
        np.testing.assert_array_equal(c[:,:,0],0.)
        np.testing.assert_allclose(split(z,np.ones_like(w))[1].mean(-1),0.,atol=1e-10)

    def test_bounds_and_decomposition(self):
        with (ROOT/'amplitude/fits.csv').open() as f:
            table={(r['seed'],r['target'],r['block'],r['method']):float(r['mse_mm2'])
                   for r in csv.DictReader(f)}
        self.assertEqual(len(table),5*3*3*11)
        for (s,t,b,m),v in table.items():
            first,second=[table[s,t,k,m] for k in ('320','336')]
            if b=='both':
                if m.startswith('scale_'):
                    self.assertGreaterEqual(v+1e-7,(first+second)/2)
                else:
                    self.assertAlmostEqual(v,(first+second)/2,places=6)
            if m=='scale_both':
                for alt in ('zero','intact','mean_only','scale_all','scale_centered'):
                    self.assertLessEqual(v,table[s,t,b,alt]+1e-7)
