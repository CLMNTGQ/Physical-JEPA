"""Information boundaries and independent checks of the learning tables."""
import csv
from pathlib import Path
import unittest

import numpy as np
import torch

from dynamics import simulate
from models import DECAY,EXTRA,NAMES,Model,action_errors,two_scales
from panels import design,public,outcomes,PANELS
from paired import observations,targets
from score import decompose,measures

ROOT=Path(__file__).parent/'results'


def read(name):
    with (ROOT/f'{name}.csv').open() as f:
        return list(csv.DictReader(f))


class PilotTests(unittest.TestCase):
    def test_partition(self):
        fit=design('fit')
        self.assertFalse(((fit[0]>1)&(fit[1]>200).any(1)).any())
        for p in ('cross','coupled'):
            m,k,tau,law,noise=design(p)
            self.assertTrue((m>1).all() and (k>200).all())
            self.assertFalse(np.isin(m,fit[0]).any() or np.isin(k,fit[1]).any())
            self.assertEqual(noise.shape,(192,3,2,25))
            for a,b in zip((m,k,tau,noise),[*design('cross')[:3],design('cross')[-1]]):
                np.testing.assert_array_equal(a,b)
        self.assertTrue((design('coupled')[3]==3).all())
        self.assertFalse((fit[3]==3).any())

    def test_physical_null(self):
        a,b=simulate(1.,200.,[.04,.28],.60,0)
        np.testing.assert_array_equal(a,b)
        t=np.arange(1,26)*.02
        omega=np.sqrt(200-1.5**2)
        exact=600*np.exp(-1.5*t)*np.sin(omega*t)/omega
        np.testing.assert_allclose(a,exact,atol=.00001,rtol=0.)
        with self.assertRaises(ValueError):
            simulate(1.,200.,.16,.60,0,dt=.003)

    def test_future_and_partner_isolation(self):
        torch.manual_seed(47)
        x=torch.randn(7,3,2,25)
        altered=x.clone()
        altered[:,2]=0
        for name in NAMES+EXTRA:
            net=Model(name).eval()
            p,_=net(x)
            other,_=net(altered)
            np.testing.assert_array_equal(p[:,0].detach(),other[:,0].detach())
            swapped,_=net(x[:,[0,2,1]])
            torch.testing.assert_close(p,swapped.flip(1))
            if net.latent:
                with torch.no_grad():
                    for v in net.teacher.parameters():
                        v.zero_()
                torch.testing.assert_close(p,net(x)[0],rtol=0,atol=0)
            with self.assertRaises(ValueError):
                net(x[:,:2])

    def test_ema_target(self):
        torch.manual_seed(48)
        net=Model('interventions')
        x=torch.randn(10,3,2,25)
        y=torch.randn(10,2,3,25,requires_grad=True)
        loss=net.objective(x,y)
        loss.backward()
        self.assertIsNone(y.grad)
        self.assertTrue(all(v.grad is None for v in net.teacher.parameters()))
        self.assertTrue(any(v.grad.abs().sum()>0 for v in net.encoder.parameters()))
        t=next(net.teacher.parameters())
        e=next(net.encoder.parameters())
        with torch.no_grad():
            e.add_(2)
        before=t.clone()
        net.update_teacher()
        torch.testing.assert_close(t,DECAY*before+(1-DECAY)*e)

    def test_loss_terms(self):
        x=torch.arange(2*3,dtype=torch.float).reshape(1,2,3,1)
        self.assertAlmostEqual(action_errors(x,True,False).item(),2.)
        self.assertAlmostEqual(action_errors(x,False,True).item(),9.)
        self.assertAlmostEqual(action_errors(x).item(),11.)

    def test_transform(self):
        x=torch.randn(3,25,dtype=torch.float64)
        u=two_scales(x)
        dev=u[:,5:].reshape(3,5,4)
        restored=u[:,:5,None]+torch.cat((dev,-dev.sum(-1,keepdim=True)),-1)
        torch.testing.assert_close(x,restored.flatten(1))

    def test_primary_definition(self):
        p=np.zeros((1,5,2,3,25))
        p[:,:,0,:,9]=[1,2,3]
        p[:,:,1,:,9]=1
        m=measures(p,np.zeros_like(p[0]))
        np.testing.assert_allclose(m['signed'],5/3)
        np.testing.assert_allclose(m['action'],4)
        np.testing.assert_allclose(m['trajectory'],5/75)

    def test_counterfactual(self):
        x=observations().reshape(2,192,3,2,25)
        np.testing.assert_array_equal(x[0,:,:,0],x[1,:,:,0])
        self.assertTrue((np.max(abs(x[0]-x[1]),axis=(1,2,3))>0).all())
        y=targets()
        midpoint=np.repeat(y.mean(0,keepdims=True),2,axis=0).reshape(1,384,2,3,25)
        scores=decompose(midpoint,y)
        self.assertAlmostEqual(scores['mean_component_mm'],0.)
        self.assertAlmostEqual(scores['weak_floor_mm'],scores['rmse_mm'])
        actual=outcomes('cross')
        np.testing.assert_array_equal(y[0,1::3],actual[1::3])
        np.testing.assert_array_equal(y[1,2::3],actual[2::3])
        np.testing.assert_array_equal(x[0,1::3],public('cross')[0][1::3])

    def test_archived_scores(self):
        rows=read('summary')
        fits=read('fits')
        errors=read('family_mse')
        curves=read('horizons')
        for panel in PANELS:
            group=[r for r in errors if r['panel']==panel]
            self.assertEqual(len(group),192)
            for r in rows:
                if r['panel']!=panel or r['group']!='all':
                    continue
                m=r['model']
                avg=np.mean([float(x[m]) for x in group])
                self.assertAlmostEqual(avg,float(r['signed_mm'])**2)
                vals=[float(x['signed_mm'])**2 for x in fits if x['panel']==panel and x['model']==m]
                self.assertAlmostEqual(np.mean(vals),avg)
                profile=[x for x in curves if x['panel']==panel and x['model']==m]
                if profile:
                    self.assertEqual(len(profile),25)
                    self.assertAlmostEqual(float(profile[9]['signed_mm'])**2,avg)
                    all_ticks=np.mean([float(x['signed_mm'])**2 for x in profile])
                    self.assertAlmostEqual(all_ticks,float(r['trajectory_mm'])**2)

    def test_coupling_grid(self):
        from robustness import GRID,CENTER,sources,target
        np.testing.assert_array_equal(sources(GRID[CENTER]),public('coupled')[0])
        np.testing.assert_array_equal(target(GRID[CENTER]),outcomes('coupled'))
        rows=read('coupling')
        self.assertEqual(len(rows),9*14)
        central={r['model']:r for r in read('matched') if r['panel']=='coupled'}
        for q in GRID:
            sub=[r for r in rows if (float(r['mass_kg']),float(r['link_N_m']))==q]
            self.assertEqual(len(sub),14)
            self.assertLess(max(float(r['drift_mm']) for r in sub),.01)
            for name in ('direct_both','interventions','jepa'):
                group={r['seed']:r for r in sub if r['model']==name}
                self.assertEqual(len(group),4)
                for k in ('signed_mm','window_mm','full_mm','action_mm'):
                    a=np.mean([float(r[k])**2 for s,r in group.items() if s!='all'])
                    self.assertAlmostEqual(a,float(group['all'][k])**2)
                if q==GRID[CENTER]:
                    self.assertAlmostEqual(float(group['all']['signed_mm']),float(central[name]['signed_mm']))
        self.assertEqual(len(read('coupling_check')),10)
        for r in read('coupling_check'):
            self.assertLessEqual(float(r['max_prediction_drift_mm']),.0001)
