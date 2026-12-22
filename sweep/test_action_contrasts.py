"""Cross-check positions, hidden coordinates, paired loads and archived scores."""

import csv
import unittest
from itertools import combinations

import numpy as np

from action_contrasts import PAIRS, archive, components, effects, latent_effects, powers
from common import FAMILIES, FIT, ROOT


def table(name):
    with (ROOT / "action_contrasts" / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


class Check(unittest.TestCase):
    def test_pair_order_and_shift(self):
        self.assertEqual(list(zip(*PAIRS)), list(combinations(range(8), 2)))
        x = np.random.default_rng(42).integers(-100, 100, size=(5, 3, 12, 2, 8))
        shifted = components(x + np.arange(12)[None, None, :, None, None])
        for name in ("action_gap", "load_gap"):
            np.testing.assert_array_equal(components(x)[name], shifted[name])
        for i, (a, b) in enumerate(zip(*PAIRS)):
            delta = x[..., a] - x[..., b]
            np.testing.assert_array_equal(shifted["action_gap"][..., i], delta)
            np.testing.assert_array_equal(
                shifted["load_gap"][:, 0, ..., i], delta[:, 2] - delta[:, 0]
            )

    def test_load_cancellation_on_additive_forecasts(self):
        # The archive really separates load-varying and tile-varying source edges.
        for first in FAMILIES[FIT::8]:
            with np.load(ROOT / "bank" / f"inputs-{first}.npz") as f:
                h = f["history"]
                self.assertTrue((h[:, :, :, :, :2] == h[:, :, :1, :, :2]).all())
                self.assertTrue((h[:, :, :, :, 1:] == h[:, :1, :, :, 1:]).all())
        rng = np.random.default_rng(74)
        m = rng.normal(size=(1, 4, 3, 1, 8, 2))
        t = rng.normal(size=(1, 4, 1, 12, 8, 2))
        np.testing.assert_allclose(components(effects(m + t))["load_gap"], 0, atol=1e-14)
        # A product provides a counterexample to cancellation.
        self.assertGreater(np.std(components(effects(m * t))["load_gap"]), 0)

    def test_repeat_identity(self):
        np.testing.assert_allclose(powers(np.array([[2.], [2.]])), (4, 4, 0))
        np.testing.assert_allclose(powers(np.array([[3.], [-3.]])), (9, -9, 18))
        with self.assertRaises(ValueError):
            components(np.ones((3, 12, 2, 7)))

    def test_latent_sign_axes_and_energy(self):
        x = np.zeros((2, 3, 12, 2, 8, 32))
        x[0, 2, 1, 0, 0, 7] = 3
        y = latent_effects(x)
        self.assertEqual(y["load_gap"][0, 7, 0, 1, 0, 0], -3)
        self.assertEqual((y["action_gap"] ** 2).sum(), 7 * 9)
        rows = table("latent")
        self.assertEqual(len(rows), 20)
        for r in rows:
            power = float(r["teacher_power"])
            gain = 1 - float(r["error_power"]) / power
            self.assertAlmostEqual(gain, float(r["gain_fraction"]), places=8)
            ratio = float(r["forecast_power"]) / power
            self.assertAlmostEqual(ratio, float(r["rms_ratio"]) ** 2, places=8)

    def test_summary_from_centered_actions(self):
        y, preds = archive()
        rows = table("summary")
        self.assertEqual(len(rows), len(preds) * 4)
        self.assertEqual(len(table("pairs")), len(preds) * 28)
        self.assertEqual(len(table("grid")), len(preds) * 36)
        for name, p in preds.items():
            # Compute mean pair loss without constructing any command pair.
            e = p - y[None]
            var = e.var(axis=-1).mean((1, 2, 3, 4)) * 16 / 7
            row = next(r for r in rows if r["target"] == "action_gap" and r["model"] == name)
            self.assertAlmostEqual(np.sqrt(var).mean(), float(row["rmse_mm"]), places=8)
            self.assertAlmostEqual(var.mean(), float(row["mse_mm2"]), places=7)


if __name__ == "__main__":
    unittest.main()
