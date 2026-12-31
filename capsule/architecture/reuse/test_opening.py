"""Independent enumeration of the image of the conditional-mean operator."""
from itertools import product
import json
from pathlib import Path
import unittest

import numpy as np
import torch

from basis import affine_basis, layout, monomials, rank
from capacity import exact_example, run
from opening import CompiledOpening, moments, terms, write
from routing import energies
from model import CapsuleJEPA, unpack


def check_basis(d, rules, degree, biased):
    # Reconstruct the conditional mean of every monomial directly on fibers.
    x = np.array(list(product((-1., 1.), repeat=d)))
    gates, free = layout(d, rules)
    width = d-len(rules)
    packets = write(torch.tensor(x), rules)
    y = unpack(packets, width).numpy().astype(float)
    means = np.zeros((len(gates), 2, 2))
    if biased:
        means = np.random.default_rng(815).uniform(-.9, .9, means.shape)
    keys, mat, shift = affine_basis(d, rules, degree, means=means)
    out = np.column_stack([y[:, idx].prod(1) for idx in keys])
    old = np.column_stack([x[:, idx].prod(1) for idx in monomials(d, degree)])
    expected = out @ mat.T + shift
    bits, group, counts = np.unique(y, axis=0, return_inverse=True, return_counts=True)
    np.testing.assert_array_equal(counts, 2**len(rules))
    assert len(bits) == 2**width
    w = np.ones(len(x))
    for j, (t, a, b) in enumerate(gates):
        survivor = np.where(x[:, t] < 0, x[:, b], x[:, a])
        hidden = np.where(x[:, t] < 0, x[:, a], x[:, b])
        local = means[j, (x[:, t] > 0).astype(int), (survivor > 0).astype(int)]
        w *= 1 + hidden*local
    # Unequal packet probabilities are irrelevant to conditional averaging.
    w *= 1+.3*y[:, 0]
    for i in range(len(bits)):
        block = group == i
        actual = np.average(old[block], axis=0, weights=w[block])
        np.testing.assert_allclose(expected[block], np.tile(actual, (block.sum(), 1)), atol=1e-12)
    return int(np.linalg.matrix_rank(mat)), len(keys)


class BasisTests(unittest.TestCase):
    def test_image_for_all_degrees(self):
        for d, rules in [(4, [(1, 0, 3)]), (6, [(0, 1, 2), (3, 5, 4)]),
                         (7, [(5, 1, 3), (2, 4, 6)]), (5, [(-1, 1, 1), (2, 3, 4)])]:
            for biased in (False, True):
                for degree in range(1, d+1):
                    actual, size = check_basis(d, rules, degree, biased)
                    self.assertEqual(actual, size)
                    self.assertEqual(actual, rank(d-len(rules), len(layout(d, rules)[0]), degree))

    def test_rank_and_invalid_layouts(self):
        self.assertEqual([rank(16, k, 2) for k in (0, 1, 2, 4, 8)], [136, 150, 165, 198, 276])
        with self.assertRaises(ValueError):
            layout(6, [(0, 1, 2), (2, 3, 4)])
        with self.assertRaises(ValueError):
            affine_basis(4, [(0, 1, 2)], means=np.ones((1, 2, 2)))

    def test_moments_and_unavoidable_penalty(self):
        d = 6
        rng = np.random.default_rng(11)
        coef = rng.normal(size=(len(terms(d)), 3))
        x = np.array(list(product((-1., 1.), repeat=d)))
        f = np.column_stack([x[:, term].prod(1) for term in terms(d)]) @ coef
        e, g = moments(coef, d)
        a, b = energies(f)
        np.testing.assert_allclose(e, 3*a, atol=1e-12)
        np.testing.assert_allclose(g, 3*b, atol=1e-12)
        for t, i, j in [(0, 3, 5), (1, 0, 4), (5, 2, 1)]:
            keys, mat, shift = affine_basis(d, [(t, i, j)])
            self.assertFalse(shift.any())
            missing = (mat.T @ coef)[[len(k) == 3 for k in keys]]
            pair = lambda h, l: coef[terms(d).index(tuple(sorted((h, l))))]
            analytic = sum(np.sum((pair(i, l)-pair(j, l))**2)/4 for l in range(d) if l not in (t,i,j))
            self.assertAlmostEqual(np.sum(missing**2), analytic)

    def test_counterexample(self):
        self.assertEqual(exact_example(), dict(fixed=[50,72,86,86], packet=36, quadratic=72, lifted=36))

    def test_biased_reader(self):
        torch.manual_seed(2026)
        model = CapsuleJEPA.quadratic(bits=4, rank=6, latent=3).opening.double()
        rule = (0, 2, 3)
        m = np.array([[[-.7, .3], [.2, -.8]]])
        reader = CompiledOpening(model, rule, rule, body_means=m, support_means=-m)
        x = torch.tensor(list(product((-1., 1.), repeat=4)), dtype=torch.double)
        b, s = x.repeat_interleave(len(x), dim=0), x.repeat((len(x), 1))
        q = torch.linspace(.1, .7, len(b), dtype=torch.double)[:, None]

        def alternatives(u, mean):
            z = torch.where(u[:, 0] > 0, u[:, 2], u[:, 3])
            mu = torch.tensor(mean[0])[(u[:, 0] > 0).long(), (z > 0).long()]
            for v in (-1, 1):
                y = u.clone()
                y[torch.arange(len(u)), torch.where(u[:, 0] > 0, 3, 2)] = v
                yield y, (1+v*mu[:, None])/2

        with torch.no_grad():
            actual = reader(write(b, rule), write(s, rule), q)
            ref = sum(h*j*model(i, k, q) for (i,h),(k,j) in
                      product(alternatives(b, m), alternatives(s, -m)))
        torch.testing.assert_close(actual, ref, rtol=1e-11, atol=1e-12)

    def test_nonlocal_failure(self):
        # Nonlocal hidden signs can introduce a term beyond the compiled span.
        z = np.array(list(product((-1., 1.), repeat=5)))
        outside = z[:, 1]*z[:, 2]*z[:, 3]
        keys = affine_basis(6, [(0, 4, 5)])[0]
        dictionary = np.column_stack([z[:, k].prod(1) for k in keys])
        np.testing.assert_array_equal(dictionary.T @ outside, 0)
        # Input x_4+x_5 includes the survivor plus a nonlocal hidden mean.
        target = z[:, -1]+.5*outside
        self.assertAlmostEqual(np.mean((target-dictionary @ (dictionary.T @ target/len(z)))**2), .25)

    def test_residual_energy(self):
        import residual
        r = residual.run()["pooled"]
        p = json.loads(Path(__file__).with_name("capacity.json").read_text())["pilot"]["pooled"]
        self.assertAlmostEqual(r["extra_signed_rmse"], p["original"]["remainder"], places=5)
        self.assertAlmostEqual(r["support_only"]**2 + r["mixed"]**2, r["extra_signed_rmse"]**2)
        self.assertAlmostEqual(2*r["mixed"]**2, r["extra_double_rmse"]**2)
        self.assertAlmostEqual(r["mixed_fraction"], .9247113, places=5)

    def test_alias_and_complementary_anchors(self):
        import design
        data = design.run()
        for case, (n, gap) in {"quadratic":(256,18), "compiled":(304,18), "cubic":(676,200)}.items():
            item = data[case]
            self.assertEqual(item["observed_rank"], n-gap)
            self.assertEqual(item["augmented_rank"], n)
            self.assertEqual(item["remaining_pairs"], 512-gap)
            self.assertEqual(len(set(map(tuple, item["proposed_extra_pairs"]))), gap)

    def test_architecture_replay(self):
        new = run()
        old = json.loads(Path(__file__).with_name("capacity.json").read_text())
        for case in ("small", "large", "double"):
            self.assertLess(new[case]["maximum_error"], 1e-12)
            self.assertEqual(new[case]["per_role_features"], old[case]["per_role_features"])
        for name in ("projected", "original"):
            for key, value in new["pilot"]["pooled"][name].items():
                self.assertAlmostEqual(old["pilot"]["pooled"][name][key], value, places=5)


if __name__ == "__main__":
    unittest.main()
