"""Independent enumeration of the writer guarantee and a tight example."""
from collections import defaultdict
from itertools import permutations, product
import unittest

import numpy as np

from pairing import Pairing, block_reader, distances, fit_writers, pair, worst_error


def matchings(items):
    if not items:
        yield []
    for k in range(1, len(items)):
        for rest in matchings(items[1:k]+items[k+1:]):
            yield [(items[0], items[k])] + rest


def possibilities(d):
    for pairs in matchings(list(range(len(d)))):
        code = np.empty(len(d), dtype=int)
        for k, (i, j) in enumerate(pairs):
            code[i] = code[j] = k
        yield Pairing(code, max(d[i, j] for i, j in pairs))


def oracle(f, body, support):
    # Direct minimax decoder on each four-message query, allowing unrelated answers.
    # Also evaluate the single potential reader independently for the same messages.
    ranges = defaultdict(list)
    worst = 0.
    z = block_reader(f, body, support)
    for q, x in enumerate(f):
        for i, j in permutations(range(len(x)), 2):
            for u, v in permutations(range(x.shape[1]), 2):
                a, b = body.code[[i, j]]
                c, d = support.code[[u, v]]
                answer = x[i, u]-x[j, u]-x[i, v]+x[j, v]
                prediction = z[q, a, c]-z[q, b, c]-z[q, a, d]+z[q, b, d]
                ranges[q, a, b, c, d].append(answer)
                worst = max(worst, abs(answer-prediction))
    return max((max(values)-min(values))/2 for values in ranges.values()), worst


def witness(epsilon):
    a, r = np.array(list(product((-1., 1.), repeat=2))).T[:, :, None]
    b, s = a.T, r.T
    return (r*b+a*s+epsilon*a*b)[None]


class WriterTests(unittest.TestCase):
    def test_invariance_to_main_effects(self):
        rng = np.random.default_rng(1281)
        f = rng.integers(-15, 16, (3, 6, 8))
        g = f+rng.integers(-30, 30, (3, 1, 8))+rng.integers(-30, 30, (3, 6, 1))
        for x, y in ((f, g), (f.transpose(0, 2, 1), g.transpose(0, 2, 1))):
            np.testing.assert_array_equal(distances(x), distances(y))
        body, support = fit_writers(f)
        self.assertEqual(worst_error(g, body, support), worst_error(f, body, support))

    def test_exact_bottleneck(self):
        for n in (2, 4, 6, 8):
            f = np.random.default_rng(736+n).normal(size=(3, n, 5))
            d = distances(f)
            p = pair(d)
            self.assertEqual(p.diameter, min(a.diameter for a in possibilities(d)))
            self.assertEqual(p.diameter, np.max(d[p.code[:, None] == p.code]))
            self.assertEqual([p.write(i) for i in range(n)], p.code.tolist())
            with self.assertRaises(ValueError):
                p.write(-1)

    def test_all_balanced_maps_and_decoders(self):
        rng = np.random.default_rng(627)
        for n in (4, 6):
            f = rng.integers(-10, 11, (2, n, 4)).astype(float)
            best = np.inf
            for body, support in product(possibilities(distances(f)),
                                         possibilities(distances(f.transpose(0, 2, 1)))):
                r, w = oracle(f, body, support)
                self.assertLessEqual(max(body.diameter, support.diameter), r)
                self.assertLessEqual(r, w)
                self.assertLessEqual(w, body.diameter+support.diameter)
                self.assertEqual(w, worst_error(f, body, support))
                best = min(r, best)
            self.assertLessEqual(worst_error(f, *fit_writers(f)), 2*best)

    def test_transfer_bound_and_unbounded_additive_errors(self):
        rng = np.random.default_rng(9213)
        f = rng.integers(-15, 16, (2, 4, 4))
        main = rng.integers(-2000, 2001, (2, 1, 4))+rng.integers(-2000, 2001, (2, 4, 1))
        best = min(oracle(f, p, q)[0] for p, q in product(
            possibilities(distances(f)), possibilities(distances(f.transpose(0, 2, 1)))))
        for err in (np.zeros_like(f), rng.integers(-1, 2, f.shape)):
            estimate = f+err+main
            tau = distances(estimate-f).max()
            self.assertEqual(tau, distances(err).max())
            b, s = fit_writers(estimate)
            cost = worst_error(f, b, s, fitted=estimate)
            self.assertLessEqual(cost, worst_error(estimate, b, s)+tau)
            self.assertLessEqual(cost, 2*best+3*tau)
            self.assertEqual(cost, worst_error(f, b, s, fitted=f+err))
        with self.assertRaises(ValueError):
            worst_error(f, b, s, fitted=f[:1])

    def test_factor_cannot_be_improved(self):
        for e in (1/4, 1/16, 1/256, 1/4096):
            f = witness(e)
            body, support = fit_writers(f)
            for x in (body, support):
                np.testing.assert_array_equal(x.code, [0, 0, 1, 1])
                self.assertEqual(x.diameter, 4)
            self.assertEqual(oracle(f, body, support), (8., 8.))
            results = [oracle(f, p, q) for p, q in product(
                possibilities(distances(f)), possibilities(distances(f.transpose(0, 2, 1))))]
            self.assertEqual(min(r[0] for r in results), 4*(1+e))
            self.assertEqual(min(r[1] for r in results), 4*(1+e))

    def test_grid_size_and_zero_loss(self):
        f = np.arange(32.)[:, None]*np.arange(32.)[None, :]
        x = f.repeat(2, 0).repeat(2, 1)[None]
        body, support = fit_writers(x)
        self.assertEqual(body.diameter+support.diameter, 0.)
        self.assertEqual(worst_error(x, body, support), 0.)
        self.assertEqual(block_reader(x, body, support).shape, (1, 32, 32))
        self.assertLess(max(body.code), 32)

    def test_reject_incomplete_inputs(self):
        for f in (np.zeros((2, 4, 3)), np.full((2, 4, 4), np.nan), np.zeros((4, 4))):
            with self.assertRaises(ValueError):
                fit_writers(f)
        for d in (np.array([[0, -1], [-1, 0]]), np.array([[0, 1], [2, 0]])):
            with self.assertRaises(ValueError):
                pair(d)


if __name__ == "__main__":
    unittest.main()
