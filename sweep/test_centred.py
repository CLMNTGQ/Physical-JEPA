import unittest
from hashlib import sha256
from itertools import product

import numpy as np
import torch

from geometry import measure,match
from pilot_alignment import alignment
from pilot_manifest import BRIDGES, BODIES, SURFACES, audit, identity, packet
from pilot_contract import numerical_screen


def case(body,surface,a,step=.0025,seed=1):
    w={'rigid':surface=='rigid'}
    if surface in SURFACES:
        w.update(tau_s=.08 if surface=='fast' else .8,gap_m=.0079)
    elif surface.startswith('linear'):
        w.update(linear_stiffness_N_m=int(surface[6:]))
    return dict(schema='demiurge/scenario-2',physics_dt_s=step,friction_index='dof',
                seed=seed,payload_kg=float(body)/1000,surfaces=[w],prefixes=[[[a,50]]],
                suffixes=[a]),dict(prefix=0,suffix=0,surface=0)


class Tests(unittest.TestCase):
    def test_constant(self):
        for c in (0.,.1,-3.):
            a=measure(np.full((3,8,2),c))
            self.assertEqual((a['variation'],a['effective_rank'],a['within_command']),(0,0,0))

    def test_rank(self):
        x=np.tile(np.eye(8),(32,1,1))
        a=measure(x)
        self.assertAlmostEqual(a['variation'],7/8)
        self.assertAlmostEqual(a['effective_rank'],7.)
        self.assertAlmostEqual(a['within_command'],0.)
        np.testing.assert_array_equal(match(x),100.)
        np.testing.assert_array_equal(match(x*0),12.5)
        x[:16]=x[:16,::-1]
        np.testing.assert_array_equal(match(x),0.)

    def test_screen(self):
        x=np.zeros((4,2,2,2,2,8,4,2))
        def check():
            return numerical_screen(x,range(4),upstream_passed=True)['decision']
        x[:,:,:,1,0,:,-1,0]=4.
        self.assertEqual(check(),'hold_action')
        x[:,:,:,1,0,:,-1,0]+=np.arange(8)-3.5
        self.assertEqual(check(),'audit_sources_only')
        x[:,:,1,1,0,:,-1,0]=x[:,:,1,1,0,::-1,-1,0].copy()
        self.assertEqual(check(),'hold_action')

    def test_alignment(self):
        rng=torch.Generator().manual_seed(1)
        x=torch.randn(4,2,2,2,8,3,generator=rng,requires_grad=True)
        y=torch.randn(x.shape,generator=rng,requires_grad=True)
        a,b=[torch.autograd.grad(alignment(x,t),x)[0] for t in (y,y.flip(4))]
        self.assertFalse(torch.allclose(a,b))
        self.assertFalse(y.grad is not None)
        z=x[:,:1]
        g=[torch.autograd.grad((z-t.detach()).square().mean(),x)[0] for t in (y,y.flip(1))]
        torch.testing.assert_close(*g)

    def test_access(self):
        rows=[]
        def add(stage,family,parent,seed,*args):
            cfg,branch=case(*args,seed=seed)
            rows.append(dict(id=len(rows),stage=stage,family=family,parent=parent,scenario=cfg,branch=branch))
        for stage in ('normalize','fit','readout','target_update','tune','calibrate'):
            f=1 if stage in ('tune','calibrate') else 0
            add(stage,str(f),str(f),f,'0','rigid',2)
        for i,b,s,a,dt in product((2,3),BODIES,SURFACES,range(8),(.0025,.00125)):
            add('evaluate','test',str(i),i,b,s,a,dt)
        ids=list(range(len(rows)))
        self.assertEqual(audit(rows,ids),('test',))
        with self.assertRaises(ValueError):
            audit(rows[:-1],ids)
        with self.assertRaises(ValueError):
            audit(rows[:-1],ids[:-1])
        rows[-1]['parent']='another'
        with self.assertRaises(ValueError):
            audit(rows,ids)
        rows[-1]['parent']='3'
        rows[3]['scenario'],rows[3]['branch']=case('15','fast',2,seed=0)
        with self.assertRaises(ValueError):
            audit(rows,ids)

    def test_sources(self):
        rows=[]
        expected={}
        for m,f in BRIDGES:
            for body,floor in [('15',f),(m,f),(m,'fast')]:
                for cmd in (5,2):
                    x=np.full((120,20),len(rows),dtype='<f8')
                    expected[body,floor,cmd]=sha256(x.tobytes()).hexdigest()
                    rows.append((*case(body,floor,cmd),np.arange(20,2401,20),x))
        def read():
            return packet(rows,'15','fast',.0025,expected)
        before=read()
        rows.reverse()
        np.testing.assert_array_equal(before,read())
        rows[0][-1][0,0]+=1
        with self.assertRaises(ValueError):
            read()
        cfg,b=case('35','linear900',2)
        cfg['surfaces'][0]['rest_s']=.1
        with self.assertRaises(ValueError):
            identity(cfg,b)
