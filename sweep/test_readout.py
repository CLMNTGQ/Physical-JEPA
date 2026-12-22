"""Small tests of the privileged readout diagnostic. No external simulator required."""

import csv
import unittest

import numpy as np

from common import FIT, ROOT, bank
from readout import diagnostics, predict, ridge, signal, signed, splits, truth


def table(name):
    with (ROOT / "readout" / name).open() as f:
        return list(csv.DictReader(f))


class Check(unittest.TestCase):
    def test_partitions(self):
        count = np.zeros((32, 36), int)
        for fit, test, keep, pair in splits():
            self.assertFalse(set(test) & set(fit))
            self.assertEqual(len(fit) * len(keep) * 2, 1088)
            self.assertEqual(set(keep), set(range(36)) - set(pair))
            self.assertEqual(pair[0] % 12, 0)
            self.assertEqual(pair[0] // 12, pair[1] // 12)
            count[test, pair[1]] += 1
        self.assertTrue((count.reshape(32, 3, 12)[:, :, 1:] == 1).all())

    def test_blind_labels_and_excluded_inputs(self):
        rng = np.random.default_rng(108)
        x = rng.normal(size=(32, 3, 2, 12, 8, 3))
        y = rng.normal(size=x.shape[:-1] + (2,))
        # Pair at payload index 1 and tile 7, assessed on families 320 to 335.
        before = predict(x, y)[:16, 19].copy()
        for k in (0, 7):
            x[16:, 1, :, k] += 1e5
            y[16:, 1, :, k] -= 1e5
        # The reverse fold legitimately uses the modified labels.
        y[:16] = -1e5
        after = predict(x, y)[:16, 19]
        np.testing.assert_array_equal(before, after)

    def test_dual(self):
        rng = np.random.default_rng(30)
        x = rng.normal(size=(7, 9))
        x[:, 2] = 2
        y = rng.normal(size=(7, 2))
        test = rng.normal(size=(3, 9))
        sd = x.std(0)
        sd[sd == 0] = 1
        a, b = ((v - x.mean(0)) / (sd * 3) for v in (x, test))
        dual = y.mean(0) + b @ a.T @ np.linalg.solve(a @ a.T + 0.05 * np.eye(7), y - y.mean(0))
        np.testing.assert_allclose(ridge(x[None], y[None], test[None])[0], dual, atol=1e-10)

    def test_launch_axes_and_repeatability(self):
        data = bank(ROOT / "bank")["xy"][FIT:].astype(float) * 1000
        target = truth(data)
        d = signed(target)
        np.testing.assert_array_equal(d.reshape(32, 3, 12, 2, 8).swapaxes(2, 3),
                                      data[:, :, :, :1, :, 0] - data[..., 0])
        stats = diagnostics(target, target)
        self.assertEqual(stats["same"]["effect"].max(), 0)
        np.testing.assert_allclose(stats["cross"]["effect"].mean(),
                                   np.mean((d[:, :, 0] - d[:, :, 1]) ** 2))
        for expected, observed in zip(signal(d), table("repeatability.csv"), strict=True):
            for key, value in expected.items():
                if key != "command":
                    np.testing.assert_allclose(value, float(observed[key]), rtol=1e-8)

    def test_summary(self):
        rows = table("scores.csv")
        self.assertEqual(len(rows), 12 * 9)
        for r in rows:
            if r["command"] in ("0", "5"):
                for launch in ("same", "cross"):
                    self.assertLess(float(r[launch + "_effect_rmse_mm"]), 1e-8)
        for pair in table("contrasts.csv"):
            key = pair["launch"] + "_" + pair["metric"] + "_rmse_mm"

            def mse(which):
                return np.mean([float(r[key]) ** 2 for r in rows
                                if r["model"] == pair[which] and r["command"] == "all"])

            delta = mse("first") - mse("second")
            self.assertAlmostEqual(delta, float(pair["mse_gap_mm2"]), places=6)
            self.assertAlmostEqual(delta, (float(pair["first_half"]) +
                                           float(pair["second_half"])) / 2, places=6)


if __name__ == "__main__":
    unittest.main()
