"""Analytic checks and independent checks of both archived decisions."""
from itertools import product
import json
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from panel import JOBS, ROOT, TRAIN, observed, key, inputs, response, basis, QUERY, split
from metric_path import Bank, common_path, envelope, normalized
from allocation import exact
from learn import ARMS, coord, kernel
from freeze import digest, frozen, opening, payload
from evaluate import ALL, MAIN, errors, guarded, pooled
from protect import (SEEDS2, PANELS, METHODS, population, rotation, affine_cuts, labels,
                     fixed_centers, pure_centers, route, evidence, compile_all)
from protect_freeze import files
from protect_score import ideal
from robust import cut_distances, recover_two, safe


def load(name):
    return json.loads((ROOT/name).read_text())


class Exposure(TestCase):
    def test_only_calibration_responses_requested(self):
        for job in JOBS:
            with patch("panel.response", wraps=response) as f:
                p = observed(job)
            f.assert_called_once()
            edges, commands = f.call_args.args[-2:]
            np.testing.assert_array_equal(edges, p.data.observed)
            np.testing.assert_array_equal(commands, TRAIN)
            self.assertFalse(set(map(tuple, edges)) & set(map(tuple, p.data.query)))
            self.assertEqual(p.repeats.shape, (2, 3, 112, 8))
            self.assertEqual(p.fresh.shape, (2, 12, 4))
        for job in PANELS:
            with patch("protect.response", wraps=response) as f:
                s = evidence(job)
            f.assert_called_once()
            np.testing.assert_array_equal(f.call_args.args[-2], s.data.observed)
            np.testing.assert_array_equal(f.call_args.args[-1], TRAIN)

    def test_change_of_basis(self):
        for seed in SEEDS2:
            q = rotation(seed, 8)
            np.testing.assert_allclose(q @ q.T, np.eye(8), atol=1e-12)
        p, q = map(observed, JOBS[:2])
        np.testing.assert_array_equal(p.repeats, q.repeats)
        np.testing.assert_allclose(p.fresh @ basis(JOBS[0][0], "rotated"), q.fresh)

    def test_rare_and_forced(self):
        edges = split("disjoint")[1]
        y = response(103, inputs(103), edges, QUERY)
        np.testing.assert_array_equal(errors(y[None], y, None, edges), 0.)
        codes = np.zeros((1, 2, 12), dtype=np.uint8)
        out = errors(np.zeros_like(y)[None], y, codes, edges)[0]
        np.testing.assert_allclose(out[-3:], [2.25, 1, 1])
        with self.assertRaises(ValueError):
            errors(y[None], y, codes, edges)

    def test_ridge_linearity(self):
        s = observed(JOBS[-1])
        p = s.data
        x = np.stack((p.bodies[:, 0, :4], p.supports[:, 0, :4]))
        np.testing.assert_allclose(kernel(x, p.observed, s.repeats).mean(0),
                                   kernel(x, p.observed, p.y), atol=1e-10)

    def test_three_bits(self):
        with self.assertRaises(ValueError):
            opening(np.ones((2, 8, 4)), np.full((2, 2, 12), 8, dtype=np.uint8), None, None)


class Intervals(TestCase):
    def test_exposed_ties(self):
        self.assertEqual(envelope([0, 1, .5], [1, 0, .5]), [(0, .5, 0), (.5, 1, 1)])
        lines = envelope([0, 4, .9, 2], [4, 0, .9, 2])
        self.assertEqual([x[-1] for x in lines], [0, 2, 1])
        np.testing.assert_allclose([r for l, r, _ in lines], [.225, .775, 1.])

    def test_against_direct_minima(self):
        rng = np.random.default_rng(99)
        for _ in range(50):
            a, b = rng.normal(size=(2, 80))
            pieces = envelope(a, b)
            for s in rng.random(25):
                idx = next(j for l, r, j in pieces if l < s < r)
                self.assertEqual(idx, np.argmin((1-s)*a+s*b))

    def test_enumerated_and_dynamic(self):
        x = inputs(707)[0]
        a = np.diag([.2, 1., 5., .3])
        bank = Bank(x)
        centers, p = bank.codes(a, x)
        independent, _ = exact(x, a, 8)
        np.testing.assert_allclose(centers, independent)
        np.testing.assert_array_equal(p[0], p[1])
        self.assertEqual(len(bank.options), 159027)

    def test_joint_path(self):
        x, f = inputs(201), inputs(202)
        g = [np.diag([.6, 2., .1, 1.]), np.diag([3., 1., .01, .3])]
        banks = [Bank(role) for role in x]
        last = 0.
        for l, r, centers, codes in common_path(banks, g, f):
            self.assertEqual(last, l)
            last = r
            for t in (l+.25*(r-l), l+.75*(r-l)):
                for i, b in enumerate(banks):
                    metric = (1-t)*np.eye(4)+t*g[i]
                    c, p = b.codes(metric, f[i])
                    np.testing.assert_array_equal(c, centers[i])
                    np.testing.assert_array_equal(p, codes[i])
        self.assertEqual(last, 1.)

    def test_regularization_and_weights(self):
        np.testing.assert_array_equal(normalized(np.zeros((4, 4))), np.eye(4))
        with self.assertRaises(ValueError):
            normalized(-np.eye(4))
        a, b = np.diag([1., 5., 2.]), np.diag([1., -2., -5.])
        np.testing.assert_array_equal(coord(a, b), np.diag([1., 0., 0.]))


class Protection(TestCase):
    def test_discovery_recovers_two(self):
        for seed in SEEDS2:
            q = rotation(seed, 4)
            for x in population(seed):
                cut = affine_cuts(x @ q)
                self.assertEqual(cut.shape, (2, 5))
                y = labels(x @ q, cut)
                a = y != y[:1]
                b = x[:, 2:] != x[0, 2:]
                self.assertEqual(set(map(tuple, a.T)), set(map(tuple, b.T)))

    def test_pure_codes_and_new_inputs(self):
        seed = SEEDS2[0]
        x, fresh = population(seed)[0], population(seed+9000)[0]
        cuts = affine_cuts(x)
        c = pure_centers(Bank(x), cuts)
        z = route(fresh, c, cuts)
        for i, f in enumerate(fresh):
            self.assertEqual(route(f[None], c, cuts)[0], z[i])
        np.testing.assert_array_equal(labels(c[z], cuts), labels(fresh, cuts))
        self.assertEqual(len(np.unique(route(x, c, cuts))), 8)

    def test_fixed_bit(self):
        x = population(SEEDS2[1])[1]
        cuts = affine_cuts(x)[:1]
        c = fixed_centers(x, cuts)
        p = route(x, c, cuts)
        np.testing.assert_array_equal(p//4, labels(x, cuts).ravel())
        self.assertEqual(len(np.unique(p)), 7)

    def test_purity_constraint_can_bind(self):
        rng = np.random.default_rng(201)
        x = rng.normal(size=(12, 4))
        x[:, -1] = np.arange(12) % 2
        x[:, :-1] *= 100
        x[0, :-1] = x[1, :-1]
        cuts = np.array([[0, 0, 0, 0, 1.]])
        bank = Bank(x)
        self.assertTrue(np.any(bank.get(bank.winner(bank.base))[:, -1] % 1))
        c = pure_centers(bank, cuts)
        np.testing.assert_array_equal(c[:, -1] % 1, 0.)

    def test_ideal_signs(self):
        self.assertEqual(ideal(), {"cases":64, "cross_fail":.125, "mean_fail":.5})
        energy = (2*(1+.25*TRAIN)) @ (2*(1+.25*TRAIN))
        self.assertAlmostEqual(energy, 12.5)

    def test_singular_distance_witness(self):
        x = population(SEEDS2[3])[0]
        candidates, distance = cut_distances(x)
        i = distance.argsort()[2]
        z = candidates[i]-candidates[i].mean()
        z /= np.linalg.norm(z)
        u = x-x.mean(0)
        a = (np.eye(len(x))-np.outer(z, z)) @ u
        _, _, vh = np.linalg.svd(a, full_matrices=False)
        v = vh[-1]
        update = -np.outer(a @ v, v)
        self.assertAlmostEqual(np.linalg.norm(update, 2), distance[i])
        self.assertLess(cut_distances(x+update)[1][i], 1e-10)

    def test_perturbations_below_bound(self):
        rng = np.random.default_rng(493)
        for seed, role in product(SEEDS2, range(2)):
            q = rotation(seed, 4)
            x, fresh = [population(k)[role] @ q for k in (seed, seed+9000)]
            bound = safe(x, fresh)["radius"]
            self.assertGreater(bound, 0.)
            e, z = rng.normal(size=(2, *x.shape))
            a = x+.99*bound*e/np.linalg.norm(e, 2)
            v = fresh+.99*bound*z/np.linalg.norm(z, axis=1, keepdims=True)
            correct = labels(np.concatenate([x, fresh]), affine_cuts(x))
            result = labels(np.concatenate([a, v]), recover_two(a))
            self.assertEqual(set(map(tuple, result.T)), set(map(tuple, correct.T)))

    def test_distance_is_lipschitz(self):
        rng = np.random.default_rng(399)
        x = population(88)[0]
        delta = rng.normal(size=x.shape)*.03
        difference = abs(cut_distances(x)[1]-cut_distances(x+delta)[1])
        self.assertLessEqual(difference.max(), np.linalg.norm(delta, 2)+1e-12)


class Archives(TestCase):
    def test_fingerprints_and_fit(self):
        archive = load("forecasts.json")
        self.assertEqual(archive["files"], frozen())
        self.assertEqual(len(archive["records"]), 48)
        self.assertEqual(digest(payload(JOBS[0])), archive["records"][key(JOBS[0])])

    def test_protected_fingerprints(self):
        archive = load("gate_forecasts.json")
        self.assertEqual(archive["files"], files())
        self.assertEqual(len(archive["records"]), 24)
        self.assertEqual(digest(compile_all(evidence(PANELS[0]), PANELS[0][0])),
                         archive["records"][key(PANELS[0])])

    def test_primary_decisions(self):
        s = load("scores.json")
        for group in MAIN:
            summary = s["summary"][key(group)]
            parts = [v for k, v in s["records"].items() if k.endswith(key(group))]
            self.assertEqual(len(parts), 6)
            a = pooled(np.array(parts))
            np.testing.assert_allclose(a, [summary["means"][j] for j in ALL])
            self.assertFalse(guarded(a[ARMS.index("stable")], a[ARMS.index(summary["best"])]))
        cells = s["interpolation"]["cells"]
        self.assertFalse(any(all(row["passes"]) for row in cells))
        for a, b in zip(cells, cells[1:]):
            self.assertEqual(a["window"][1], b["window"][0])

    def test_protection_certificate(self):
        s = load("gate_scores.json")
        self.assertGreater(s["worst_certified_ratio"], .5)
        for case in s["records"].values():
            for rows in case.values():
                for arm in ("both", "right_pair"):
                    self.assertEqual(rows[s["arms"].index(arm)][5:], [0., 0.])
        self.assertFalse(s["passed"])
