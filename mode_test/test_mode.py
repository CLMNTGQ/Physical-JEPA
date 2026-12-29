import unittest
from pathlib import Path
import numpy as np
from audit import read
from experiment import CASES, BLOCK, draw, design, histories, source, outcomes, TRAIN_SEED
from learner import build, scaled
from predict import rotate

ROOT=Path(__file__).resolve().parent


class Controls(unittest.TestCase):
    def test_partition(self):
        m,k,*_=draw(TRAIN_SEED,True)
        self.assertFalse(((m[:,None]>=1.15)&(k>=220)).any())
        m,k,*_=design()
        self.assertEqual(len(m),2*BLOCK)
        self.assertTrue((m>=1.15).all() and (k>=220).all())

    def test_no_partner_access(self):
        x=source('mobile',1)
        m,k,tau,noise=design()
        k=k.copy()
        k[:,1]+=10
        y=histories((m,k,tau,noise),'mobile',1)
        np.testing.assert_array_equal(x[:,:2],y[:,:2])
        self.assertFalse(np.array_equal(x[:,2],y[:,2]))
        net=build('interventions',1801).eval()
        np.testing.assert_array_equal(net(scaled(x))[0][:,0].detach(),net(scaled(y))[0][:,0].detach())

    def test_rotation(self):
        x=source('mixed',0)
        y=rotate(x)
        np.testing.assert_array_equal(y[:,1:],x[:,1:])
        for i in range(2):
            self.assertTrue(np.array_equal(y[i*BLOCK,0],x[(i+1)*BLOCK-3,0]))

    def test_mechanics(self):
        for b in (0,1):
            a,c=[outcomes(mode,b) for mode in ('locked','mobile')]
            self.assertGreater(abs(a-c).max(),1.)
            self.assertLess(abs(a-outcomes('locked',b,.001)).max(),.01)

    def test_pooled_loss(self):
        results=ROOT/'results'
        table=read(results/'summary.csv')
        for mode,b in CASES:
            rows=[r for r in read(results/f'errors_{mode}.csv') if int(r['threshold'])==b]
            self.assertEqual([int(r['family']) for r in rows],list(range(2*BLOCK)))
            for r in table:
                if (r['mode'],int(r['threshold']))==(mode,b):
                    actual=np.sqrt(np.mean([float(x[r['model']]) for x in rows]))
                    self.assertAlmostEqual(actual,float(r['rmse_mm']),places=8)

    def test_swap_equivalence(self):
        rows=read(ROOT/'latent_results/swaps.csv')
        for r in read(ROOT/'results/change.csv'):
            if r['base']=='locked' and r['mode']=='mobile' and r['model'] in ('fixed','interventions','zero'):
                enc='fixed' if r['model']=='fixed' else 'interventions'
                op='self' if r['model']=='zero' else 'all'
                values=[float(q['mse_mm2']) for q in rows if q['encoder']==enc and q['swap']==op
                        and q['source']=='locked'+r['threshold'] and q['donor']=='mobile'+r['threshold']]
                self.assertEqual(len(values),12)
                self.assertAlmostEqual(np.sqrt(np.mean(values)),float(r['rmse_mm']),places=5)
