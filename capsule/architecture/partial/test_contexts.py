"""Checks for partial overlap, indistinguishable codes and packet-only use."""
from itertools import combinations, permutations
import json
import unittest

import numpy as np
import torch

from bridge import S, T
from contexts import ContextOpening, alignment, gap, midpoint, run
from cross_seal import forecast, fresh
from geometry import X, lerp
from sources import HERE


def worst(x):
    y = 0.
    for i, j in combinations(range(x.shape[-3]), 2):
        for k, l in combinations(range(x.shape[-2]), 2):
            d = x[..., i, k, :]-x[..., i, l, :]-x[..., j, k, :]+x[..., j, l, :]
            y = max(y, np.linalg.norm(d, axis=-1).max())
    return float(y)


class ReuseTests(unittest.TestCase):
    def test_partial_overlap_proof(self):
        rng = np.random.default_rng(76345)
        for n in range(2, 7):
            a, b = rng.normal(size=(2, 3, n, n, 3))
            for k in range(n+1):
                for l in range(n+1):
                    r, s = rng.permutation(n)[:k], rng.permutation(n)[:l]
                    p, q = midpoint(a, b, r, s)
                    overlap = b[:, r][:, :, s]
                    np.testing.assert_allclose(p[:, :k, :l], q[:, r][:, :, s], atol=1e-14)
                    opt = worst(a[:, :k, :l]-overlap)/2
                    self.assertAlmostEqual(worst(p-a), opt)
                    self.assertAlmostEqual(worst(q-b), opt)

    def test_arbitrary_offsets_and_permutations(self):
        rng = np.random.default_rng(34563)
        a = rng.normal(size=(3, 4, 4, 2))
        b = a[:, [3, 2, 0, 1]][:, :, [0, 1, 3, 2]]
        b += rng.normal(size=(3, 1, 4, 2))+rng.normal(size=(3, 4, 1, 2))
        _, value, sigma = alignment(a.reshape(3, 16, -1), b.reshape(3, 16, -1))
        self.assertLess(value, 1e-13)
        self.assertGreater(sigma, 0.1)
        a[:, 0] = a[:, 1]
        self.assertLess(gap(a.reshape(3, 16, -1)), 1e-13)

    def test_brute_alignment(self):
        rng = np.random.default_rng(873)
        a, b = rng.normal(size=(2, 3, 4, 4, 2))
        expected = min(worst(a-b[:, list(i)][:, :, list(j)])/2
                       for i in permutations(range(4)) for j in permutations(range(4)))
        _, got, _ = alignment(a.reshape(3, 16, -1), b.reshape(3, 16, -1))
        self.assertAlmostEqual(got, expected)

    def test_extra_bit_routes_commands_from_either_side(self):
        f = forecast(fresh(13007), "chosen").fitted
        x = torch.as_tensor(X)
        rng = np.random.default_rng(879)
        ids = rng.permutation(np.r_[T, S])
        for owner in ("body", "support"):
            model = ContextOpening(f, owner)
            self.assertEqual(model.table.numel(), 3*32*4)
            self.assertEqual(sum(model.bits), 5)
            b, s = model.seal("body", x), model.seal("support", x)
            self.assertEqual(b.unique().numel(), 8 if owner == "body" else 4)
            self.assertEqual(s.unique().numel(), 8 if owner == "support" else 4)
            for q in (-.88, 0., .72):
                command = torch.full((len(ids), 1), q, dtype=torch.double)
                actual = model(b[ids//8], s[ids % 8], command)
                np.testing.assert_allclose(actual, lerp(f, [q]).reshape(64, -1)[ids], atol=1e-13)
            with self.assertRaises(ValueError):
                model(b | 8, s, torch.zeros((8, 1)))

    def test_shared_nontrivial_alignment(self):
        rng = np.random.default_rng(34563)
        a = rng.normal(size=(3, 4, 4, 2))
        f = np.zeros((3, 64, 2))
        f[:, S] = a.reshape(3, 16, 2)
        f[:, T] = a[:, [1, 3, 2, 0]][:, :, [2, 1, 0, 3]].reshape(3, 16, 2)
        model = ContextOpening(f.reshape(3, 8, 8, 2))
        ids = np.r_[S, T]
        b = model.seal("body", torch.as_tensor(X[ids//8]))
        s = model.seal("support", torch.as_tensor(X[ids % 8]))
        self.assertEqual(model.table.numel(), 3*16*2)
        np.testing.assert_allclose(model(b, s, torch.zeros(32, 1)), f[1, ids])

    def test_archive(self):
        self.assertEqual(run(), json.loads((HERE/"contexts.json").read_text()))

    def test_input_guards(self):
        z = np.zeros((3, 4, 4, 2))
        with self.assertRaises(ValueError):
            midpoint(z, z, [0, 0], [1])
        with self.assertRaises(ValueError):
            midpoint(z, z, [4], [])
        with self.assertRaises(ValueError):
            ContextOpening(z)
        with self.assertRaises(ValueError):
            alignment(z, z)
