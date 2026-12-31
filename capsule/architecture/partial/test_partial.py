"""Independent checks for the sealed partial-table study and the two-bit opening."""
from itertools import product
import json
import unittest

import numpy as np
import torch

from geometry import (BASE, EXTRA, CHECK, COMMANDS, END, FIT, KNOTS, LOADING,
                      TEST, VALIDATION, X, Z, completion, contrasts, held, lerp,
                      recover, weights)
from latent import PacketOpening
from seal import forecast, interval, prepare
from sources import HERE, construct
from writers import (CODES, FIXED, PAIRS, block, error, expand, fit, independent,
                     message, optimum)


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.w = construct(12003)
        self.y = self.w.read(FIT, KNOTS)
        self.r = recover(self.y)

    def test_design(self):
        rng = np.random.default_rng(34911)
        for k in range(11):
            idx = rng.permutation(np.flatnonzero(Z.prod(1) > 0))
            sv = np.linalg.svd(BASE[idx[:24]], compute_uv=False)
            self.assertEqual(sv[-1] > 1.5, k == 10)
        np.testing.assert_array_equal(idx, np.r_[FIT, CHECK])
        np.testing.assert_array_equal(np.sort(np.r_[FIT, CHECK, TEST]), np.arange(64))
        self.assertEqual(np.linalg.matrix_rank(np.c_[BASE, EXTRA][FIT]), 24)
        self.assertEqual(np.linalg.matrix_rank(LOADING.reshape(64, -1)), 18)
        self.assertEqual((held(False).sum(), held(True).sum()), (48, 72))

    def test_no_access_to_held_pairs(self):
        calls = []
        w = self.w
        class Guard:
            direction = w.direction
            def read(self, indices, commands):
                calls.append(len(indices)*len(commands))
                if np.intersect1d(TEST, indices).size:
                    raise ValueError("held access")
                return w.read(indices, commands)
        forecast(Guard())
        self.assertEqual(calls, [72, 16])

    def test_witness_at_command_and_all_assignments(self):
        rng = np.random.default_rng(1023)
        v = rng.normal(size=4)
        v /= np.linalg.norm(v)
        q = [-.52, .33]
        for double in (False, True):
            load = contrasts(LOADING[None], double)[0]
            m, n = np.unravel_index(np.linalg.norm(load, axis=-1).argmax(), load.shape[:2])
            u = load[m, n]/np.linalg.norm(load[m, n])
            w = self.r.widths(double, q)[:, m, n]
            for side in (-1, 1):
                delta = side*self.r.radii[:, None, None]*np.outer(u, v)
                f = completion(self.r, delta)
                np.testing.assert_allclose(f.reshape(3, 64, 4)[:, FIT], self.y, atol=1e-12)
                d = contrasts(lerp(f-self.r.center, q), double)[:, m, n]
                np.testing.assert_allclose(d, side*w[:, None]*v, atol=1e-12)

    def test_indistinguishable_and_validation_blind(self):
        # Complementary cubic products agree on all even pairs, including checks.
        h = EXTRA[:, 1]-EXTRA[:, -2]
        np.testing.assert_array_equal(h[np.r_[FIT, CHECK]], 0)
        f = h.reshape(1, 8, 8, 1)
        self.assertGreater(abs(contrasts(f)[:, held(True)]).max(), 0)
        w = recover(np.zeros((3, 24, 1)))
        ok, _ = w.check(np.zeros((2, 8, 1)))
        self.assertTrue(ok)
        for sign in (-1, 1):
            z = contrasts(sign*.05*f)
            self.assertTrue(np.all(abs(z[..., 0]) <= w.widths()+1e-10))

    def test_outside_and_unsupported(self):
        # A held-only alteration evades validation and defeats the bound.
        f = self.r.center.copy()
        idx = TEST[0]
        f[:, idx//8, idx%8, 0] += 100
        passed, _ = self.r.check(lerp(f, VALIDATION).reshape(2, 64, 4)[:, CHECK])
        self.assertTrue(passed)
        self.assertGreater(np.max(np.linalg.norm(contrasts(f-self.r.center), axis=-1)
                                  -self.r.widths()), 50)
        self.assertFalse(recover(self.y, bound=0).consistent)
        with self.assertRaises(ValueError):
            interval(recover(self.y, bound=0), (0, 0), np.ones(4), True)
        veto = prepare(self.y, self.w.read(CHECK, VALIDATION)+100, self.w.direction, False)
        self.assertFalse(veto.accepted)
        with self.assertRaises(ValueError):
            veto.intervals("joint", False)

    def test_main_effects_and_rotation(self):
        f = self.r.center
        nuisance = np.arange(8)[:, None]+2*np.arange(8)[None, :]
        shifted = recover(self.y+nuisance.ravel()[FIT][None, :, None])
        np.testing.assert_allclose(contrasts(shifted.center), contrasts(f), atol=1e-11)
        np.testing.assert_allclose(shifted.radii, self.r.radii, atol=1e-12)
        q, _ = np.linalg.qr(np.random.default_rng(263).normal(size=(4, 4)))
        transformed = recover(self.y @ q)
        x, y = optimum(f, self.r.widths()), optimum(transformed.center, transformed.widths())
        self.assertAlmostEqual(x.value, y.value)
        self.assertAlmostEqual(error(f, y.best, self.r.widths()).max(), x.value)

    def test_malformed(self):
        for f in (self.y[:2], np.zeros((3, 23, 4)), self.y*np.nan):
            with self.assertRaises(ValueError):
                recover(f)
        with self.assertRaises(ValueError):
            completion(self.r, np.ones_like(self.r.high))
        for q in ([np.nan], [1.01], [[0]]):
            with self.assertRaises(ValueError):
                weights(q)


class Writers(unittest.TestCase):
    def test_matching_universe(self):
        self.assertEqual(len(set(map(tuple, CODES))), 105)
        self.assertEqual(len(set(FIXED.values())), 9)
        for c in CODES:
            np.testing.assert_array_equal(np.bincount(c), [2]*4)
        for code, p in zip(CODES, PAIRS):
            np.testing.assert_array_equal(code[p], np.repeat(np.arange(4), 2).reshape(4, 2))

    def test_independent_minima(self):
        w = construct(12004)
        f = recover(w.read(FIT, KNOTS)).center
        b, s = independent(f)
        for z, k in ((f, b), (f.swapaxes(1, 2), s)):
            costs = []
            for p in PAIRS:
                diff = z[:, p[:, 0]]-z[:, p[:, 1]]
                costs.append(np.linalg.norm(diff[:, :, :, None]-diff[:, :, None, :], axis=-1).max())
            self.assertAlmostEqual(costs[k], min(costs))

    def test_search_against_all_11025(self):
        # Independent direct average over partners, with no row deduplication.
        r = recover(construct(12002).read(FIT, KNOTS))
        f = r.center
        widths = r.widths()
        mates = np.empty_like(CODES)
        for i, p in enumerate(PAIRS):
            mates[i, p.ravel()] = p[:, ::-1].ravel()
        all_costs, simple = [], []
        for p in mates:
            g = (f+f[:, p])/2
            y = (g[:, :, mates].transpose(2, 0, 1, 3, 4)+g[None])/2
            d = (f-y).reshape(-1, 8, 8, 4)
            err = np.linalg.norm(contrasts(d), axis=-1).reshape(len(mates), 3, 28, 28)
            all_costs.append((err+widths).max(axis=(1, 2, 3)))
            simple.append(err.max(axis=(1, 2, 3)))
        for costs, margin in ((all_costs, widths), (simple, None)):
            chosen = optimum(f, margin)
            self.assertAlmostEqual(np.min(costs), chosen.value, places=10)
            self.assertAlmostEqual(np.asarray(costs)[chosen.best], chosen.value, places=10)
        zero = optimum(np.zeros_like(f))
        self.assertEqual(zero.best, (0, 0))

    def test_strict_envelope_matches_every_assignment(self):
        w = construct(12006)
        r = recover(w.read(FIT, KNOTS))
        p = (36, 82)
        b, s = CODES[list(p)]
        v = np.array([-.8, 1.1, 0., 0.])
        for double in (False, True):
            l, h = interval(r, p, v, double, [.2])
            left, right = np.full_like(l, np.inf), np.full_like(h, -np.inf)
            z = lerp(r.center, [.2])[0] @ v
            rad = lerp(r.radii, [.2])[0]*np.linalg.norm(v)
            for i, j, k, m in product(range(8), repeat=4):
                if k == m or (i == j if double else j != 0):
                    continue
                x, y = (4*b[i]+b[j] if double else b[i]), 4*s[k]+s[m]
                u, t = z[i, k]-z[i, m], LOADING[i, k]-LOADING[i, m]
                if double:
                    u -= z[j, k]-z[j, m]
                    t = t-(LOADING[j, k]-LOADING[j, m])
                a = rad*np.linalg.norm(t)
                left[0,x,y] = min(left[0,x,y], u-a)
                right[0,x,y] = max(right[0,x,y], u+a)
            np.testing.assert_allclose(l, left, atol=1e-12)
            np.testing.assert_allclose(h, right, atol=1e-12)

    def test_two_bit_forward(self):
        p = (50, 20)
        f = np.random.default_rng(772).normal(size=(3, 8, 8, 4))
        reader = PacketOpening(f, p)
        b, s = [reader.seal(a, torch.tensor(X)) for a in ("body", "support")]
        for role, m in (("body", b), ("support", s)):
            self.assertEqual(m.numpy().tobytes(), b"".join(message(p, role, x) for x in X))
        i, j = np.indices((8, 8)).reshape(2, -1)
        q = torch.tensor([.31], dtype=torch.double).repeat(64, 1)
        y = reader(b[i], s[j], q)
        z = expand(block(lerp(f, [.31]), p), p)
        np.testing.assert_allclose(y.numpy(), z.reshape(64, 4), atol=1e-12)
        with self.assertRaises(ValueError):
            reader(b[i]+4, s[j], q)

    def test_results(self):
        s = json.loads((HERE/"results.json").read_text())
        self.assertFalse(s["gate"]["robust"]["fixed"]["primary"])
        self.assertTrue(s["gate"]["independent"]["fixed"]["guard"])
        z = s["synthetic"]["methods"]["robust"]["interaction"]["signs"]
        self.assertEqual((z["strict"], z["abstained"], z["wrong"]), (4,3452,0))
        self.assertEqual(s["by_family"]["interventions"]["violations"]["interaction"], 14)


if __name__ == "__main__":
    unittest.main()
