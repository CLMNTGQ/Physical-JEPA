"""Cross-check query isolation, signed differences and both aggregation levels."""
import csv
import unittest

import numpy as np

from body import KEEP, ROOT, RULES, diagnostics, floor_rule, score
from common import bootstrap


def read(name):
    with (ROOT / "body" / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


class BodyTests(unittest.TestCase):
    def test_floor_only_independent_queries(self):
        rng = np.random.default_rng(42)
        f = rng.normal(size=(4, 2, 5, 6))
        b = rng.normal(size=f.shape)
        y = rng.normal(size=(4, 2, 5, 2, 2, 8, 42))
        predict = floor_rule((f, b), y)
        alone = predict((f[:1, :1, :1], b[:1, :1, :1]))
        altered = f.copy()
        altered[1:] = 100
        np.testing.assert_allclose(predict((altered, -b))[:1, :1, :1], alone, atol=1e-10)
        np.testing.assert_allclose(floor_rule((f, -b), y)((f, -b)), predict((f, b)), atol=1e-10)

    def test_score_by_explicit_contrasts(self):
        rng = np.random.default_rng(4)
        y = rng.normal(size=(2, 3, 4, 2, 2, 8, 42))
        p = rng.normal(size=(2, 3, 4, 2, 8, 42))
        for held in range(3):
            values = score(p, y, held)
            products = diagnostics(y, held)
            for family in range(2):
                direct, across, both = [], [], []
                for tile in range(4):
                    for a, b in zip(*np.where(~KEEP)):
                        obs = y[family, :, 0, :, a, b, 20:40] - y[family, :, tile, :, a, b, 20:40]
                        pred = p[family, :, 0, a, b, 20:40] - p[family, :, tile, a, b, 20:40]
                        direct.append((obs[held] - pred[held])**2)
                        for ref in set(range(3)) - {held}:
                            truth = obs[held] - obs[ref]
                            across.append((truth - (pred[held] - pred[ref]))**2)
                            both.append(truth[0] * truth[1])
                np.testing.assert_allclose(values[:, family], [np.mean(direct), np.mean(across)])
                self.assertAlmostEqual(products[family], np.mean(both))

    def test_family_archive(self):
        rows = read("families")
        self.assertEqual(len(rows), len(RULES)*2*5*32)
        values = {}
        for r in read("scores"):
            key = r["rule"], r["metric"]
            group = [v for v in rows if (v["rule"], v["metric"]) == key]
            self.assertEqual([(int(v["seed"]), int(v["family"])) for v in group],
                             [(s, f) for s in range(62181, 62186) for f in range(320, 352)])
            x = np.array([float(v["mse"]) for v in group]).reshape(5, 32)
            values[key] = x.mean(0)
            for name, part in zip(("rmse", "first", "second"), (x, x[:, :16], x[:, 16:])):
                self.assertAlmostEqual(float(r[name]), np.sqrt(part.mean(1)).mean(), places=8)
        weights = bootstrap()
        for r in read("contrasts"):
            d = values[r["rule"], r["metric"]] - values[r["reference"], r["metric"]]
            np.testing.assert_allclose([float(r[k]) for k in ("delta", "low", "high")],
                                       [d.mean(), *np.quantile(weights @ d, [.025, .975])], atol=2e-8)
