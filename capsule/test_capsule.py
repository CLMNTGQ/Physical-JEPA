"""Contract checks and independent checks of the archived evidence."""
import csv
from pathlib import Path
import unittest

import numpy as np
import torch

import demo
from bound import min_gap
from codec import calibrated, pack, unpack, RATES
from panels_capsule import DONOR, BLOCK, N, PILOT
from experiment import source, training
from learner import build
from predict import kernels
from score_capsule import expected, targets
from seal_forecasts import kernel_gradients, neural

ROOT = Path(__file__).resolve().parent
torch.set_num_threads(1)


def read(path):
    with (ROOT/path).open() as f:
        return list(csv.DictReader(f))


class Packets(unittest.TestCase):
    def test_exact_width_and_padding(self):
        for bits in RATES:
            widths = [4]*(bits//4)
            fields = np.arange(3*len(widths)).reshape(3, -1) % 16
            data = pack(fields, widths, bits)
            self.assertEqual(data.shape, (3, (bits+7)//8))
            np.testing.assert_array_equal(unpack(data, widths, bits), fields)
            self.assertFalse(data.flags.writeable)
        with self.assertRaises(ValueError):
            unpack(np.array([[16]], dtype=np.uint8), [4], 4)
        with self.assertRaises(ValueError):
            pack(np.array([[16]]), [4], 4)
        with self.assertRaises(ValueError):
            pack(np.array([[0, 0]]), [4, 4], 4)

    def test_training_only_and_independent_messages(self):
        x = training()[0][:, 1:].reshape(-1, 50)
        rng = np.random.default_rng(42)
        codecs = calibrated(x, rng.normal(size=(len(x), 3, 50)))
        s = source("mobile", 1)[:, 1:].reshape(-1, 50)
        for (_, bits), c in codecs.items():
            self.assertEqual(sum(c.widths), bits)
            original = c.seal(s)
            edit = s.copy()
            edit[1::2] *= -1
            np.testing.assert_array_equal(original[::2], c.seal(edit)[::2])
            np.testing.assert_array_equal(original[:1], c.seal(s[:1]))
            np.testing.assert_allclose(c.open(original)[::-1], c.open(original[::-1]), atol=1e-10)

    def test_donor_is_a_permutation_within_law_and_block(self):
        ids = np.arange(N)
        np.testing.assert_array_equal(np.sort(DONOR), ids)
        np.testing.assert_array_equal(DONOR//BLOCK, ids//BLOCK)
        np.testing.assert_array_equal(DONOR % 3, ids % 3)
        self.assertTrue(np.all(DONOR != ids))

    def test_network_derivative(self):
        net = build("direct", 1801).eval().requires_grad_(False)
        _, predict, x, grad = neural(net, lambda a: a*20.)
        for role in range(3):
            plus, minus = x[:4].copy(), x[:4].copy()
            plus[0, role, 7] += .005
            minus[0, role, 7] -= .005
            diff = (predict(plus)-predict(minus))[0, :, :, 9]/.01
            np.testing.assert_allclose(diff[0]-diff[1], grad[0, role, :, 7],
                                       atol=1e-4, rtol=.01)

    def test_kernel_derivative(self):
        x = training()[0][:4]
        grad = kernel_gradients()
        f = kernels()
        for role in range(3):
            plus, minus = x.copy(), x.copy()
            plus[0, role, 1, 3] += .001
            minus[0, role, 1, 3] -= .001
            p, q = f(plus), f(minus)
            for name in grad:
                d = (p[name]-q[name])[0, :, :, 9]/.002
                np.testing.assert_allclose(d[0]-d[1], grad[name][0, role, :, 28],
                                           atol=1e-7, rtol=1e-5)

    def test_portable_example(self):
        params, messages = demo.load()
        self.assertNotIn("teacher.net.0.weight", params)
        h = source("mixed", 0)
        for j, plate in enumerate(messages["supports"]):
            self.assertEqual(demo.seal(params, "support", h[0, j+1]), plate)
        for i, body in zip((0, DONOR[0]), messages["bodies"], strict=True):
            self.assertEqual(demo.seal(params, "body", h[i, 0]), body)
            for plate in messages["supports"]:
                for v in demo.SPEEDS:
                    y = demo.decode(params, body, plate, v)
                    self.assertEqual(y.shape, (25,))
                    self.assertTrue(np.isfinite(y).all())


class Evidence(unittest.TestCase):
    def test_manifest(self):
        rows = read("results/predictions.csv")
        keys = {(p, *config) for p in ("mixed", "mobile") for config in expected()}
        actual = {(r["panel"], r["model"], r["seed"], r["allocation"], int(r["bits"]))
                  for r in rows}
        self.assertEqual(len(keys), len(rows))
        self.assertEqual(actual, keys)
        for r in rows:
            if r["allocation"] == "full":
                continue
            for role in ("body", "support"):
                used = int(r[role+"_bits"])
                self.assertLessEqual(used, int(r["bits"]))
                self.assertLessEqual(int(r[role+"_codes"]), 1 << used)
        archived = {(r["mode"], r["threshold"], r["model"], r["seed"]): r["sha256"]
                    for r in read(PILOT/"results/fits.csv")}
        for r in read("results/replay.csv"):
            name = "interventions" if r["model"] == "sensor_jepa" else r["model"]
            key = r["panel"], str(int(r["panel"] == "mobile")), name, r["seed"]
            self.assertEqual(archived[key], r["original_sha256"])
            self.assertLessEqual(float(r["max_abs_mm"]), 1e-9)

    def test_rates_and_seed_aggregation(self):
        rows = read("results/scores.csv")
        records = read("results/fits.csv")
        key = lambda r: (r["panel"], r["model"], r["allocation"], int(r["bits"]))
        scores = {key(r): r for r in rows}
        for entry in rows:
            v = lambda field: float(entry[field])**2
            self.assertAlmostEqual(v("rmse_mm"), v("common_mm")+v("centered_mm"), places=7)
            self.assertAlmostEqual(v("rmse_mm"), (v("first_mm")+v("second_mm"))/2, places=7)
            fits = [r for r in records if key(r) == key(entry)]
            if fits:
                self.assertEqual(len(fits), 6)
                self.assertAlmostEqual(v("rmse_mm"), np.mean([float(r["rmse_mm"])**2 for r in fits]),
                                       places=7)
        for r in read("results/rates.csv"):
            failures = []
            for b in RATES:
                for p in ("mixed", "mobile"):
                    full = scores[p, r["model"], "full", 0]
                    limited = scores[p, r["model"], r["allocation"], b]
                    for field in ("first_mm", "second_mm"):
                        if float(limited[field]) > 1.05*float(full[field]):
                            failures.append(b)
            stable = next((str(i) for i in RATES if i > max(failures, default=0)), "")
            self.assertEqual(r["first_stable_bits"], stable)

    def test_partner_residuals_and_zero(self):
        scores = {(r["panel"], r["model"], r["allocation"], r["bits"]): r
                  for r in read("results/scores.csv")}
        for r in read("results/partner.csv"):
            base = scores[r["panel"], r["model"], r["allocation"], r["bits"]]
            metric = {"1": "change_first_mm", "2": "change_second_mm", "both": "change_mm"}
            self.assertAlmostEqual(float(r["error_mm"]), float(base[metric[r["block"]]]), places=8)
            self.assertAlmostEqual(float(r["error_mm"])**2, float(r["orthogonal_mm"])**2 +
                                   float(r["parallel_mm"])**2, places=8)
        for panel in [("mixed", 0), ("mobile", 1)]:
            y = targets(panel, .002)
            observed = np.sqrt(np.mean((y[:N, :, 9]-y[N:, :, 9])**2))
            self.assertAlmostEqual(observed, float(scores[panel[0], "zero", "full", "0"]["change_mm"]))

    def test_witness_certificates(self):
        rows = read("results/witnesses.csv")
        for record in read("results/bound.csv"):
            matches = [r for r in rows if (r["law"], r["epsilon_mm"]) ==
                       (record["law"], record["epsilon_mm"])]
            y = np.array([[float(r[k]) for k in ("slow_mm", "middle_mm", "fast_mm")] for r in matches])
            self.assertGreater(min_gap(y), 2*float(record["epsilon_mm"]))
            self.assertEqual(len(matches), int(record["packed"]))
            self.assertEqual(int(np.ceil(np.log2(len(matches)))), int(record["necessary_bits"]))


if __name__ == "__main__":
    unittest.main()
