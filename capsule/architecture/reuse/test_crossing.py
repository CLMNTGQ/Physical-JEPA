"""Independent checks for coverage, sparse readers, packet deployment and reversals."""
import csv
import json
from itertools import product
import unittest

import numpy as np
import torch

from crossing import crossing, group_weight, within_groups
from coverage_audit import (B, FULL, HERE, PARITY, PREFIX, S, SIGNS, Z, fit, grid,
                            load, readers, run, total_four)
from budget import (COMMON, D, EXCHANGE, FEATURES, NBYTES, ProductReader,
                    Q, SETTINGS, build, calibrate, decode, pack_tables)
from opening import write
from model import pack
from parity_stress import alternatives, compare, solve


def data(name):
    return json.loads((HERE/(name+".json")).read_text())


class Geometry(unittest.TestCase):
    def test_generic_spectrum_and_solver(self):
        rng = np.random.default_rng(128)
        for n, m, d, e in [(8, 10, 4, 3), (9, 7, 7, 6), (11, 12, 4, 5)]:
            x, y = rng.normal(size=(n, d)), rng.normal(size=(m, e))
            b, s = np.where(np.arange(n) < 3, 1, -1), np.where(np.arange(m) < 4, 1, -1)
            g = crossing(x, y, b, s)
            dense = np.kron(np.linalg.qr(x)[0], np.linalg.qr(y)[0])
            design = dense[g.observed.ravel()]
            target = rng.normal(size=len(design))
            eig = np.linalg.eigvalsh(design.T @ design)
            np.testing.assert_allclose(np.sort(g.fractions.ravel()), eig, atol=1e-12)
            ref = dense @ np.linalg.lstsq(design, target, rcond=1e-10)[0]
            np.testing.assert_allclose(g.complete(target).ravel(), ref, atol=1e-11)
            self.assertEqual(g.audit()["observed_rank"], np.linalg.matrix_rank(design))

    def test_attained_gain(self):
        rng = np.random.default_rng(516)
        a = rng.normal(size=(14, 5))
        b = rng.normal(size=(16, 5))
        model = crossing(a, b, np.tile([-1, 1], 7), np.tile([1, -1], 8))
        t = model.witness()
        obs = t[model.observed]
        np.testing.assert_allclose(model.complete(obs), t, atol=1e-12)
        self.assertAlmostEqual(np.linalg.norm(t[~model.observed])/np.linalg.norm(obs),
                               model.audit()["max_missing_gain"])
        self.assertGreater(model.audit()["max_missing_gain"], 1.)
        singular = readers(PREFIX)["compiled"]
        self.assertIsNone(singular.audit()["max_missing_gain"])
        np.testing.assert_allclose(singular.witness()[singular.observed], 0, atol=1e-12)

    def test_dependent_columns_and_validation(self):
        a = np.column_stack((Z[:, 0], Z[:, 0]))
        model = crossing(a, Z, PARITY, PARITY)
        self.assertEqual(model.audit()["columns"], 5)
        with self.assertRaises(ValueError):
            crossing(a, Z, PARITY, np.ones(32))
        with self.assertRaises(ValueError):
            crossing(a, 0*Z, PARITY, PARITY)
        with self.assertRaises(ValueError):
            model.complete(np.ones(1024))

    def test_within_rectangle_contrasts(self):
        rng = np.random.default_rng(550)
        x, y = Z[:, :4], Z[:, 2:]
        body_group, support_group = Z[:, 0], Z[:, 4]
        t = x @ rng.normal(size=(4, 3)) @ y.T
        t += rng.normal(size=(32, 1))+rng.normal(size=(1, 32))
        a = within_groups(x, body_group)
        b = within_groups(y, support_group)
        target = within_groups(within_groups(t, body_group).T, support_group).T
        model = crossing(a, b, body_group, support_group)
        self.assertEqual(model.audit()["columns"], 6)
        restricted = np.where(model.observed, t, 0)
        observed = within_groups(within_groups(restricted, body_group).T, support_group).T
        actual = model.complete(observed[model.observed])
        np.testing.assert_allclose(target, actual, atol=1e-12)

    def test_group_law(self):
        self.assertEqual(group_weight(range(16), [(0, 15)]), 15)
        self.assertEqual(group_weight([0, 1, 15], [(0, 15)]), 2)
        with self.assertRaises(ValueError):
            group_weight([1], [(0, 1), (1, 3)])
        for k in (0, 1, 2):
            groups = [(i, 4-i) for i in range(k)]
            for p in (1, 2):
                vecs = [x for x in product((0, 1), repeat=5)
                        if group_weight(np.flatnonzero(x), groups) <= p]
                h = np.column_stack([Z[:, np.flatnonzero(x)].prod(1) for x in vecs])
                for parity in (PARITY, PREFIX, Z[:, 0]*Z[:, 3]):
                    touched = [j for j in range(5) if parity[0] != parity[1 << (4-j)]]
                    balanced = not np.any(h.T @ (h*parity[:, None]))
                    self.assertEqual(balanced, group_weight(touched, groups) > 2*p)

    def test_rank_and_isometry(self):
        for name, old, new in (("quadratic", 238, 256), ("compiled", 286, 304),
                               ("cubic", 476, 476), ("free_support", 416, 512)):
            self.assertEqual(readers(PREFIX)[name].audit()["observed_rank"], old)
            audit = readers(PARITY)[name].audit()
            self.assertEqual(audit["observed_rank"], new)
            if name != "cubic":
                self.assertAlmostEqual(audit["max_missing_gain"], 1.)

    def test_interpolation_and_reversal(self):
        p = readers(PARITY)
        y = np.random.default_rng(608).normal(size=512)
        estimate = fit(y, p)
        for k in ("free_body", "free_support"):
            np.testing.assert_allclose(estimate[k][FULL], y, atol=1e-12)
        midpoint = (estimate["free_body"]+estimate["free_support"])/2
        np.testing.assert_allclose(midpoint[~FULL], estimate["quadratic"][~FULL], atol=1e-12)
        f = np.outer(Z[:, :3].prod(1), Z[:, 3:].prod(1))
        g = np.outer(Z[:, 3:].prod(1), Z[:, :3].prod(1))
        np.testing.assert_array_equal(f[FULL], g[FULL])
        np.testing.assert_array_equal(f[~FULL], -g[~FULL])
        np.testing.assert_allclose(p["free_body"].complete(f[FULL]), f, atol=1e-12)
        np.testing.assert_allclose(p["free_support"].complete(f[FULL]), g, atol=1e-12)

    def test_projected_and_nonlocal(self):
        # Independent exact degree-two tables after a uniform switch.
        model = readers(PARITY)["compiled"]
        y = model.body @ np.random.default_rng(270).normal(size=(16, 19)) @ model.support.T
        np.testing.assert_allclose(model.complete(y[FULL]), y, atol=1e-12)
        high = np.outer(Z[:, 1:4].prod(1), Z[:, 0])
        np.testing.assert_allclose(total_four(high[FULL]), high)
        np.testing.assert_allclose(model.complete(high[FULL]), 0, atol=1e-12)

    def test_archived_tables(self):
        actual, expected = run(), data("coverage")
        self.assertEqual(actual["protocol_sha256"], expected["protocol_sha256"])
        self.assertLess(actual["max_average_identity_error"], 1e-10)
        for arm, a in actual["pooled"].items():
            for metric, x in a.items():
                self.assertAlmostEqual(x, expected["pooled"][arm][metric], places=6)


class Budget(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = pack_tables(grid(load())[0])
        cls.models = build(cls.raw)

    def test_completeness_and_cost(self):
        self.assertEqual([Q.sum(), EXCHANGE.sum(), COMMON.sum(), len(Q)], [256, 256, 156, 386])
        self.assertTrue(np.array_equal(Q & EXCHANGE, COMMON))
        self.assertEqual(NBYTES, 29)
        for name, n in {"quadratic":9216, "exchange":9216, "select_99":9209,
                        "select_100":9245, "total_four":13896}.items():
            self.assertEqual(len(self.models[name]), n)
            self.assertEqual(n, data("budget")["pilot"]["results"][name]["bytes"])

    def test_calibration_only(self):
        masked = self.raw.copy()
        masked[:, np.repeat(~FULL, 2, 0).reshape(32, 2, 32)] = np.nan
        self.assertEqual(self.models, build(masked))
        with self.assertRaises(ValueError):
            calibrate(np.zeros((9, 512)), design=np.equal.outer(PREFIX, PREFIX))

    def test_top_k_and_codec(self):
        observed = self.raw.mean((2, 4))[:, FULL]
        coef, masks = calibrate(observed)
        candidate = ~COMMON
        ranking = np.linalg.norm(coef, axis=0)*(D > 0)
        for name in ("select_99", "select_100"):
            chosen = masks[name]
            self.assertGreaterEqual(ranking[candidate & chosen].min(),
                                    ranking[candidate & ~chosen].max())
            values, active = decode(self.models[name], name)
            np.testing.assert_array_equal(active, chosen)
            np.testing.assert_array_equal(values, coef[:, chosen].astype(np.float32))
            bad = bytearray(self.models[name])
            bad[NBYTES-1] |= 128
            with self.assertRaises(ValueError):
                decode(bad, name)
            with self.assertRaises(ValueError):
                decode(self.models[name][:-1], name)
        self.assertTrue(np.array_equal(calibrate(observed, masks["select_99"])[1]["copy_99"],
                                       masks["select_99"]))

    def test_torch_reader_all_pairs(self):
        x = torch.tensor(Z)
        left = pack(x.repeat_interleave(32, 0))
        right = pack(x.repeat(32, 1))
        for arm, raw in self.models.items():
            f = ProductReader(raw, arm)
            c, mask = decode(raw, arm)
            for i, (_, k) in enumerate(SETTINGS):
                idx = torch.full((len(left),), i//3)
                actual = f(left, right, idx, torch.full_like(idx, k))
                target = FEATURES[:, :, mask] @ c[i]
                np.testing.assert_allclose(actual.numpy().reshape(32, 32), target, atol=1e-11)
        with self.assertRaises(ValueError):
            f(left, right, idx, torch.full_like(idx, 3))
        with self.assertRaises(ValueError):
            f(left+32, right, idx, idx)

    def test_fibers_and_settings(self):
        from coverage_audit import fibers
        for rule in (B, S):
            p = write(torch.tensor(SIGNS), rule)
            np.testing.assert_array_equal(p[fibers(rule)][:, :, 0],
                                          np.repeat(pack(torch.tensor(Z)).numpy(), 2, 1))

    def test_gain_identity_and_sharpness(self):
        rng = np.random.default_rng(890)
        y = rng.normal(size=(9, 512))
        c, params = solve(y, FULL)
        base = (c @ FEATURES.reshape(1024, -1).T).reshape(9, 32, 32)
        delta = (params["select_99"]-params["quadratic"])*(D > 0)
        a = compare(np.repeat(np.repeat(base, 2, 1), 2, 2).reshape(9, 32, 2, 32, 2),
                    PARITY, PARITY)["gain_analysis"]
        self.assertGreater(a["radius"], 0)
        h = 3*a["radius"]*delta/np.linalg.norm(delta)
        perturbation = (h @ FEATURES.reshape(1024, -1).T).reshape(9, 32, 32)
        for factor in (1., 1.01):
            trial = base-2*factor*perturbation*(~FULL)
            np.testing.assert_array_equal(trial[:, FULL], base[:, FULL])
            raw = np.repeat(np.repeat(trial, 2, 1), 2, 2).reshape(9, 32, 2, 32, 2)
            result = compare(raw, PARITY, PARITY)["gain_analysis"]
            self.assertAlmostEqual(result["actual_norm"], factor*a["radius"])
            if factor == 1:
                self.assertAlmostEqual(result["held_gain"], 0, places=10)
            else:
                self.assertLess(result["held_gain"], 0)

    def test_archive_aggregation(self):
        with (HERE/"budget.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        report = data("budget")
        for arm, result in report["transfer"].items():
            sel = [r for r in rows if r["model"] == "interventions" and r["seed"] != "1801"
                   and r["reader"] == arm]
            self.assertEqual(len(sel), 45)
            for metric, key in (("signed_rmse", "held_signed"), ("double_rmse", "held_double")):
                self.assertAlmostEqual(np.sqrt(np.mean([float(r[metric])**2 for r in sel])),
                                       result[key]["rmse"])
        for arm, obj in report["controls"].items():
            self.assertEqual(len(obj["select_99"]["held_signed"]["by_seed"]), 6)

    def test_alternatives(self):
        seen = set()
        r = data("robustness")
        for key, b, s in alternatives():
            same = np.equal.outer(b, s)
            seen.add(same.tobytes())
            self.assertEqual(same.sum(), 512)
            self.assertIn(key, r["summary"])
            np.testing.assert_array_equal(FEATURES[same].T @ FEATURES[same], 512*np.eye(386))
        self.assertNotIn(FULL.tobytes(), seen)
        self.assertEqual(len(seen), 21)
        self.assertEqual(sum(m["passed"] for m in r["summary"].values()), r["passed"])


if __name__ == "__main__":
    unittest.main()
