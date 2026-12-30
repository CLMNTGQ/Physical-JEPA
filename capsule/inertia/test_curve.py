"""Numerical checks and independent aggregation of the two-body evaluations."""
import csv
from pathlib import Path
import unittest
import numpy as np
from curve import weighting, query, KNOTS, P, responses

HERE = Path(__file__).resolve().parent


def read(name):
    with (HERE/"results"/(name+".csv")).open() as f:
        return list(csv.DictReader(f))


class Functional(unittest.TestCase):
    def test_metric_on_all_switches(self):
        rng = np.random.default_rng(763)
        basis, gamma = weighting(rng.normal(size=(30, 17)), True)
        x = rng.normal(size=(23, 17))
        y = x@basis
        delta = x[:, :, None]-x[:, None, :]
        np.testing.assert_allclose(np.mean(y*y, axis=1), np.mean(x*x, axis=1) +
                                   gamma/2*np.mean(delta**2, axis=(1, 2)), atol=1e-12)
        np.testing.assert_allclose(P@P, P, atol=1e-13)
        np.testing.assert_allclose(y@np.linalg.inv(basis), x, atol=1e-13)

    def test_read_late(self):
        example = np.array([[KNOTS, 2*KNOTS], [KNOTS, 2*KNOTS]])
        speeds = np.array([.24, .42, .6])
        for r in (.5, .739, 1., 1.5):
            out = query(example, np.array([r, r]), speeds)
            np.testing.assert_allclose(out[:, 0], np.tile(speeds*r, (2, 1)))
            np.testing.assert_allclose(out[:, 1], 2*out[:, 0])
        with self.assertRaises(ValueError):
            query(example, np.array([1., 1.6]), speeds)

    def test_free_curve_and_late_samples(self):
        h = np.arange(1, 26)*.02
        trace = np.array([150., 500.])[:, None]*h
        result = responses(trace)
        np.testing.assert_allclose(result, np.full(len(KNOTS), 200.), atol=1e-11)
        trace[:, 10:] = 0.
        np.testing.assert_array_equal(result, responses(trace))

    def test_no_partner_key_in_support(self):
        keys = {}
        for r in read("curve_hashes"):
            key = tuple(r[k] for k in ("panel", "model", "seed", "bits", "rule"))
            self.assertEqual(keys.setdefault(key, r["support_sha256"]), r["support_sha256"])
        self.assertEqual(len(keys), 240)
        for r in read("frozen"):
            if r["bits"] != "0":
                self.assertEqual(len(r["packet_sha256"]), 64)

    def test_original_and_group_consistency(self):
        rows = read("scores")
        with (HERE.parent/"results/scores.csv").open() as f:
            old = {(r["panel"], r["model"], r["bits"]): r for r in csv.DictReader(f)
                   if r["allocation"] in ("response", "full", "parameters")}
        for r in rows:
            if r["group"] in ("mobile", "mixed") and r["rule"] == "original" and r["block"] == "both":
                a = old[r["group"], r["model"], r["bits"]]
                self.assertAlmostEqual(float(r["change_mm"]), float(a["change_mm"]), places=8)
                self.assertAlmostEqual(float(r["endpoint_mm"]), float(a["rmse_mm"]), places=8)
        for name in ("scores", "paired_scores", "curve_scores"):
            points = {(r["group"], r["model"], r["bits"], r["rule"], r.get("arm"), r["block"]):r
                      for r in read(name)}
            for key, r in points.items():
                group, *rest, block = key
                if block != "both":
                    continue
                for field in ("endpoint_mm", "change_mm"):
                    average = np.mean([float(points[group, *rest, b][field])**2 for b in ("1", "2")])
                    self.assertAlmostEqual(float(r[field]), np.sqrt(average), places=8)
                    if group == "mixed":
                        parts = [float(points[g, *rest, block][field])**2
                                 for g in ("spring", "relax", "threshold")]
                        self.assertAlmostEqual(float(r[field]), np.sqrt(np.mean(parts)), places=8)

    def test_every_curve_fit(self):
        archive = read("curve_fits")
        groups = {}
        for row in archive:
            key = tuple(row[k] for k in ("group", "model", "bits", "rule", "arm"))
            groups.setdefault(key, []).append(row)
        for row in read("curve_scores"):
            if row["block"] != "both":
                continue
            key = tuple(row[k] for k in ("group", "model", "bits", "rule", "arm"))
            fits = groups[key]
            self.assertEqual([int(a["seed"]) for a in fits], list(range(1801, 1807)))
            for field in ("endpoint_mm", "change_mm"):
                self.assertAlmostEqual(float(row[field]),
                                       np.sqrt(np.mean([float(a[field])**2 for a in fits])), places=8)


if __name__ == "__main__":
    unittest.main()
