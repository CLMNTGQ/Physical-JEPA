from pathlib import Path
import sys
import unittest
import numpy as np
from common import infer
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from panels_capsule import ACTIONS  # imports the pinned experiment
from experiment import integrate


class Cancellation(unittest.TestCase):
    def test_mobile_linear(self):
        mass = np.array([.70, 1.20, 1.40])
        body = integrate(mass[:, None], 200., .16, .15, "mobile", 0, .001)
        supports = integrate(1., np.array([225., 275.]), .16, .15, "mobile", 0, .001)
        supports = np.tile(supports[None, :, None], (len(mass), 1, 1, 1))
        estimates = infer(body, supports)
        for r in estimates.values():
            self.assertLess(np.max(abs(r-mass[:, None])), .04)

    def test_partner_independence(self):
        body = integrate(np.array([1.3])[:, None], 200., .16, .15, "plain", 0)
        plate = integrate(1., np.array([225., 290.]), .16, .15, "plain", 0)[None, :, None]
        initial = infer(body, plate)
        plate[:, 1] *= .7
        edited = infer(body, plate)
        for kind in initial:
            np.testing.assert_array_equal(initial[kind][:, 0], edited[kind][:, 0])


if __name__ == "__main__":
    unittest.main()
