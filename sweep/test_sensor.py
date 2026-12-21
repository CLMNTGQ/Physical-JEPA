"""Architecture and leakage tests for the actual sweep network."""

import unittest

import torch
from sensor_jepa import DECAY, SensorJEPA, check_module


class TestSensorJEPA(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(431)
        self.cmd = torch.randn(8, 3)
        self.net = SensorJEPA("paired_jepa", self.cmd)
        self.h = torch.randn(4, 3, 3, 326)
        self.y = torch.randn(4, 8, 160, requires_grad=True)

    def test_stop_gradient_and_update(self):
        old = [w.clone() for w in self.net.teacher.parameters()]
        loss, (base, pair, var) = self.net.objective(self.h, self.y)
        torch.testing.assert_close(loss, base + pair + 0.1 * var)
        loss.backward()
        check_module(self.net)
        self.assertIsNone(self.y.grad)
        self.assertGreater(float(next(self.net.encoder.parameters()).grad.abs().sum()), 0)
        torch.optim.SGD(self.net.parameters(), lr=0.5).step()
        for w, prev in zip(self.net.teacher.parameters(), old):
            self.assertTrue(torch.equal(w, prev))
        self.net.update_target()
        for w, src, prev in zip(self.net.teacher.parameters(), self.net.encoder.parameters(), old):
            torch.testing.assert_close(w, prev * DECAY + (1 - DECAY) * src.detach())
        self.assertFalse(torch.equal(old[0], next(self.net.teacher.parameters())))

    def test_candidate_order_and_independence(self):
        a = self.net(self.h)[0]
        self.assertEqual(a.shape, (4, 8, 32))
        self.assertFalse(torch.equal(a[:, 1], a[:, 2]))
        other = self.h.clone()
        other[1:] = 0
        self.assertTrue(torch.equal(a[0], self.net(other)[0][0]))
        self.net.commands.copy_(self.cmd.flip(0))
        torch.testing.assert_close(a.flip(1), self.net(self.h)[0])
        self.assertFalse(torch.equal(a, self.net(other)[0]))

    def test_fixed_target(self):
        self.net.mode = "fixed_teacher"
        old = next(self.net.teacher.parameters()).clone()
        with torch.no_grad():
            next(self.net.encoder.parameters()).zero_()
        self.net.update_target()
        self.assertTrue(torch.equal(old, next(self.net.teacher.parameters())))


if __name__ == "__main__":
    unittest.main()
