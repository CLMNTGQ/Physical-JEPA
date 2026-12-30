import unittest
import numpy as np
from mass import DT, transfer, convolution, predict, infer_training_ratio


class MassOperator(unittest.TestCase):
    def setUp(self):
        self.t = DT*np.arange(1, 26)
        self.h = np.sin(15.*self.t)/15.

    def test_free_mass(self):
        for r in (.55, 1., 1.3, 1.45):
            np.testing.assert_allclose(transfer(self.t, r), self.t, atol=1e-13, rtol=0.)

    def test_volterra_equation(self):
        for r in (.55, 1.3, 1.45):
            y = transfer(self.h, r)
            residual = y-self.h-(r-1.)*(self.h-convolution(self.h, y))
            np.testing.assert_allclose(residual, 0, atol=2e-14)

    def test_inverse_and_composition(self):
        np.testing.assert_allclose(transfer(self.h, 1.), self.h, atol=1e-14)
        np.testing.assert_allclose(transfer(transfer(self.h, 1.4), 1./1.4), self.h, atol=1e-14)
        np.testing.assert_allclose(transfer(transfer(self.h, .7), 1.3),
                                   transfer(self.h, .7*1.3), atol=1e-14)

    def test_causality(self):
        h = self.h.copy()
        h[10:] += .003
        np.testing.assert_array_equal(transfer(h, 1.28)[:10], transfer(self.h, 1.28)[:10])

    def test_spring_response(self):
        r = 1.30
        exact = np.sqrt(r)*np.sin(15.*self.t/np.sqrt(r))/15.
        self.assertLess(np.max(abs(transfer(self.h, r)-exact)), .001)

    def test_proxy_recovers_exact_discrete_ratios(self):
        r = np.array([.65, 1., 1.15, 1.35])
        traces = np.zeros((4, 3, 2, 25))
        traces[:, 1:, 0] = 150.*self.h
        target = np.zeros((4, 2, 3, 25))
        target[:, :, 0] = 240.*transfer(np.tile(self.h, (4, 1)), r)[:, None]
        np.testing.assert_allclose(infer_training_ratio(traces, target), r, atol=1e-13)

    def test_domain_and_scale(self):
        with self.assertRaises(ValueError):
            transfer(self.h, 0.)
        with self.assertRaises(ValueError):
            transfer(self.h, np.nan)
        speeds = np.array([.24, .42, .60])
        traces = 1000.*np.array([.15, .50])[:, None]*self.h
        for rule in ("linear", "interpolate"):
            np.testing.assert_allclose(predict(traces, 1., speeds, rule), 1000.*speeds[:, None]*self.h,
                                       rtol=1e-13, atol=1e-11)


if __name__ == "__main__":
    unittest.main()
