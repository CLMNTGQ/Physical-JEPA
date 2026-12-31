"""Independent, simulator-free tests of the finite-table claims and recorded scores."""
import csv
from itertools import permutations, product
import json
import unittest

import numpy as np

from packets import (CAL, HERE, LAST, ONE, PARITY, SIGNS, bank, codes, decode,
                     energy, fit, losses, mates, seal, training, write)
from axes import permutation, summary
from evaluate import grid, load
from evaluate_reuse import run, summarize, unpack
from margins import distance, margins, run as geometry
from routing import costs, decode as decode_route, energies, joint_costs, mate, optimum, rules, seal as emit
from stress import ids, rectangles
from writers import average, center_supports, costs as old_costs, independent, optimize


def check_replay(x, y):
    if isinstance(x, dict):
        assert x.keys() == y.keys()
        for key in x:
            check_replay(x[key], y[key])
    elif isinstance(x, list):
        for a, b in zip(x, y, strict=True):
            check_replay(a, b)
    elif isinstance(x, float):
        np.testing.assert_allclose(x, y, atol=3e-7, rtol=2e-5)
    elif x != y:
        raise AssertionError((x, y))


def archive(name):
    return json.loads((HERE / name).read_text())


class MathematicalChecks(unittest.TestCase):
    def test_suffix_decomposition(self):
        rng = np.random.default_rng(16)
        f = rng.normal(size=(12, 12, 3))
        c, left, right = losses(energy(f))
        direct, b, s = old_costs(f)
        for actual, expected in ((c[:, :, :2, :2], direct), (left[:, :2], b), (right[:, :2], s)):
            np.testing.assert_allclose(actual*48, expected)
        for i, j in product((1, 2, 3), repeat=2):
            t = center_supports(f)
            residual = t-average(t, np.arange(12) ^ i, np.arange(12) ^ j)
            self.assertAlmostEqual(np.mean(residual**2), c[:, :, i-1, j-1].mean())

    def test_margins_and_transfer(self):
        rng = np.random.default_rng(28)
        a = rng.normal(size=(16, 2))**2
        for c in (a, a[:, ::-1], np.ones_like(a)):
            result = margins(c, 255)
            all_rules = (np.arange(65536)[:, None] >> np.arange(16)) & 1
            r = c[np.arange(16), all_rules].mean(1)
            self.assertAlmostEqual(result["best"], min(r))
            self.assertAlmostEqual(result["one"], min(r[ONE]))
            self.assertAlmostEqual(result["regret"], r[255]-min(r))
        self.assertAlmostEqual(margins(a, 255)["regret"] + margins(a[:, ::-1], 255)["regret"],
                               np.abs(a[:, 1]-a[:, 0]).mean())

    def test_independent_can_fail(self):
        x, y = np.array(list(product((-1, 1), repeat=2))).T
        # The suffix coefficient matrix is [[0, 2], [2, 1]].
        t = 2*np.outer(x, y)+2*np.outer(y, x)+np.outer(y, y)
        c, b, s = old_costs(t[:, :, None].astype(float))
        self.assertEqual(independent(b, s), (1, 1))
        self.assertEqual(c[0, 0, 1, 1] / 16, 8.)
        self.assertEqual(optimize(c)[1] / 16, 5.)
        for u, v in product((1, 2), repeat=2):
            p = (t + t[np.arange(4)^u])*.5
            q = (t + t[:, np.arange(4)^v])*.5
            pq = (p+p[:, np.arange(4)^v])*.5
            self.assertAlmostEqual(np.mean((t-pq)**2), np.mean((t-p)**2)+np.mean((t-q)**2)
                                   -np.mean((t-p-q+pq)**2))

    def test_nearest_tie_and_opposite_ranking(self):
        x, y = np.array(list(product((-1, 1), repeat=2))).T.astype(float)
        def project(w):
            return lambda f: np.einsum("...i,i,j->...j", f, w, w)/4
        p = lambda t: project(x)(t[..., 0])[..., None]
        q = lambda t: project(y)(t[..., 0])[..., None]
        for a, b in ((3., 1.), (2., 2.), (0., 4.), (0., 0.)):
            t = (a*x+b*y)[None, None, :, None]
            d = distance(t, p, q)
            self.assertAlmostEqual(d["projected_radius"], (a-b)/np.sqrt(2))
            if a > b:
                for scale in (.999, 1.001):
                    change = scale*(a-b)*.5*(y-x)
                    u = t+change[None, None, :, None]
                    self.assertEqual(np.linalg.norm(u-p(u)) < np.linalg.norm(u-q(u)), scale < 1.)

    def test_identical_observations_can_prefer_opposite_suffixes(self):
        h = np.array([int(i//4).bit_count() % 2 for i in range(64)])
        held = h[:, None] != h[None, :]
        z = np.where(held, 0., SIGNS[:, 5])
        x, y = (np.where(held, SIGNS[:, i], z) for i in (4, 5))
        np.testing.assert_array_equal(x[~held], y[~held])
        for table, winner in [(x, 0), (y, LAST)]:
            err = [np.mean((table-average(table, mates(0), mates(mask)))[held]**2)
                   for mask in (winner, LAST-winner)]
            self.assertEqual(err, [0., 1.])


class AxisSelection(unittest.TestCase):
    def test_all_rules_by_direct_projection(self):
        rng = np.random.default_rng(888)
        for d in range(2, 7):
            x = rng.normal(size=(2**d, 7, 3))
            modes = rules(d)
            e, g = energies(x)
            exact = [np.mean(((x-x[mate(d, rule)])*.5)**2) for rule in modes]
            np.testing.assert_allclose(costs(e, g), exact, atol=1e-14)
            self.assertAlmostEqual(min(exact), optimum(e, g)[0])
            self.assertEqual(len(set(tuple(mate(d, a)) for a in modes)), d+d*(d-1)*(d-2))

    def test_walsh_cross_terms(self):
        rng = np.random.default_rng(61)
        coeff = rng.normal(size=(64, 3))
        subsets = list(product((0, 1), repeat=6))
        characters = np.array([np.prod(SIGNS[:, np.array(z, bool)], axis=1) for z in subsets])
        e, g = energies(characters.T @ coeff)
        for i in range(6):
            keep = np.array(subsets)[:, i] == 1
            self.assertAlmostEqual(e[i], np.mean((coeff[keep]**2).sum(0)))
            for t in range(6):
                if i == t:
                    continue
                base = np.flatnonzero(keep & (np.array(subsets)[:, t] == 0))
                flips = base ^ (1 << (5-t))
                self.assertAlmostEqual(g[i, t], 2*np.mean((coeff[base]*coeff[flips]).sum(0)))
        self.assertAlmostEqual(np.abs(energies(SIGNS @ rng.normal(size=(6, 3)))[1]).max(), 0.)
        odd = np.sum(subsets, axis=1) % 2 == 1
        self.assertAlmostEqual(np.abs(energies(characters[odd].T @ coeff[odd])[1]).max(), 0.)

    def test_strict_conditional_gain_and_ties(self):
        t, a, b = SIGNS[:, :3].T
        x = np.where(t < 0, b, a)
        e, g = energies(np.column_stack([x, 3*SIGNS[:, 3:]]))
        r, winner = optimum(e, g)
        self.assertAlmostEqual(r, 0.)
        self.assertGreater(min(e), 0.)
        self.assertEqual(winner, (0, 1, 2))
        self.assertEqual(optimum(*energies(np.zeros((8, 2))))[1], (-1, 0, 0))

    def test_joint_projection_by_exhaustion(self):
        rng = np.random.default_rng(12)
        for d in (2, 3, 4):
            t = center_supports(rng.normal(size=(2**d, 2**d, 2)))
            m = [mate(d, r) for r in rules(d)]
            full = [[np.mean((t-average(t, u, v))**2) for v in m] for u in m]
            np.testing.assert_allclose(joint_costs(t), full, atol=1e-13)

    def test_permutation_and_sign_flip_invariance(self):
        rng = np.random.default_rng(2026)
        x = rng.normal(size=(64, 4))
        ref = np.sort(costs(*energies(x)))
        for axes in ((1, 3), (0, 4), (2, 5), (5, 1)):
            for flip in (0, 7, 61):
                idx = permutation(axes)^flip
                np.testing.assert_allclose(np.sort(costs(*energies(x[idx]))), ref, atol=1e-14)
        # Permuting the prefix relabels the switches. Swapping the retained
        # candidates only complements them.
        mask = 35297
        for perm in permutations(range(4)):
            for swap in (False, True):
                order = list(perm)+([5, 4] if swap else [4, 5])
                idx = ((SIGNS > 0) @ (1 << (5-np.array(order)))).astype(int)
                transformed = sum((((mask >> (idx[4*i]//4)) & 1) ^ swap) << i for i in range(16))
                np.testing.assert_array_equal(mates(mask)[idx], idx[mates(transformed)])

    def test_route_packets(self):
        for mode in rules(6):
            pairs = mate(6, mode)
            packets = [emit(x, mode) for x in SIGNS]
            self.assertEqual(len(set(packets)), 32)
            for i, p in enumerate(packets):
                self.assertEqual(set(decode_route(p, 6, mode)), {i, pairs[i]})
        for row in (-np.ones(17), np.ones(17)):
            packet = emit(row, (7, 3, 14))
            self.assertEqual(len(packet), 2)
            self.assertIn(0 if row[0] < 0 else 131071, decode_route(packet, 17, (7, 3, 14)))
        with self.assertRaises(ValueError):
            emit(-np.ones(6), (0, 0, 1))


class Pilot(unittest.TestCase):
    def test_bytes(self):
        for policy in ONE+[PARITY, 35712]:
            stream = codes(policy)
            self.assertEqual(len(set(stream)), 32)
            for i, row in enumerate(SIGNS):
                packet = write(row, policy)
                self.assertEqual(packet[0], stream[i])
                self.assertEqual(set(decode(packet, policy)), {i, mates(policy)[i]})
        with self.assertRaises(ValueError):
            decode(bytes([32]), 0)

    def test_hiding_all_evaluation_targets(self):
        tables, _ = grid(load())
        for o in (0, 1):
            allowed = np.zeros((64, 64), bool)
            for a, b in rectangles(o):
                allowed[np.ix_(ids(a), ids(b))] = True
            def masked(r, k, i, j):
                self.assertIn((r, k), CAL)
                return {tag: np.where(allowed[:, :, None], x, np.nan)[np.ix_(i, j)]
                        for tag, x in tables[r, k].items()}
            part = training(masked, o)
            result = fit(part)
            expected = archive("sealed.json")["primary" if not o else "reverse"]["policies"]
            self.assertEqual({name: list(pair) for name, pair in result.items()},
                             {name: item["rules"] for name, item in expected.items()})
            for a, b in rectangles(1-o):
                for name, item in expected.items():
                    x, _ = unpack(name, item, "body", ids(a))
                    y, _ = unpack(name, item, "support", ids(b))
                    self.assertFalse(allowed[np.ix_(x.ravel(), y.ravel())].any())

    def test_replay(self):
        self.assertEqual(seal(), archive("sealed.json"))
        check_replay(run(), archive("results.json"))
        check_replay(geometry(), archive("margins.json"))

    def test_archived_crossfit(self):
        rows = list(csv.DictReader((HERE / "transfer.csv").read_text().splitlines()))
        self.assertEqual(len(rows), 41*18)
        for mode in ("refit", "unchanged"):
            ref = archive("transfer.json")["primary"][mode]
            for reader in ("completion", "single"):
                cohort = [r for r in rows if r["model"] == "interventions" and r["mode"] == mode
                          and r["seed"] != "1801" and r["reader"] == reader]
                self.assertEqual(len(cohort), 45)
                for key in ("one", "fixed", "with_parity"):
                    got = np.mean([float(r[key+"_signed"])**2 for r in cohort])**.5
                    self.assertAlmostEqual(ref["readers"][reader]["scores"][key]["signed"], got)

    def test_axis_archive(self):
        rows = list(csv.DictReader((HERE/"axes.csv").read_text().splitlines()))
        v = summary(rows)
        self.assertEqual(v["one"]["vs_fixed"]["better"], 43)
        self.assertEqual(v["one"]["vs_fixed"]["worse"], 1)
        self.assertAlmostEqual(v["one"]["vs_fixed"]["median"], 0.)
        self.assertEqual(v["different"], 28)


if __name__ == "__main__":
    unittest.main()
