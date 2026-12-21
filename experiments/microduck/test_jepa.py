"""Architecture smoke tests; synthetic tensors are not scientific evidence."""
import unittest
import torch
from jepa import JEPA, objective


class TestJEPA(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.model = JEPA()
        self.x = torch.randn(4,3,6,8,20)
        self.s = torch.randn(4,3,6,3)
        self.a = torch.randn(4,8,3)
        self.h = torch.ones(4,8,1)
        self.y = torch.randn(4,8,20)

    def test_action_horizon(self):
        m=self.model
        p=m(self.x,self.s,self.a,self.h)
        self.assertEqual(p.shape,(4,8,16))
        self.assertFalse(torch.allclose(p,m(self.x,self.s,self.a+1,self.h)))
        self.assertFalse(torch.allclose(p,m(self.x,self.s,self.a,self.h/2)))
        torch.testing.assert_close(p,m(self.x,self.s,self.a,self.h))

    def test_ema_and_gradients(self):
        m=self.model
        old=[p.clone() for p in m.target.parameters()]
        loss,_=objective(m,self.x,self.s,self.a,self.h,self.y,0.5)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(all(p.grad is None for p in m.target.parameters()))
        self.assertTrue(any(p.grad is not None for p in m.online.parameters()))
        torch.optim.SGD(m.parameters(),lr=0.01).step()
        for p,q in zip(m.target.parameters(),old):
            torch.testing.assert_close(p,q)
        m.update_target(0.9)
        for p,q,r in zip(m.target.parameters(),old,m.online.parameters()):
            torch.testing.assert_close(p,0.9*q+0.1*r)

    def test_independent_worlds(self):
        m=self.model
        p=m(self.x,self.s,self.a,self.h)
        x=self.x.clone()
        x[1]+=10
        q=m(x,self.s,self.a,self.h)
        torch.testing.assert_close(p[0],q[0])
        torch.testing.assert_close(p[2:],q[2:])


if __name__=="__main__":
    unittest.main()
