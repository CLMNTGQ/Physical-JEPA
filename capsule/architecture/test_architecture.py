"""Deterministic unit tests. No optimizer, new trajectory or evaluation family."""
import json
from itertools import combinations, permutations, product
import unittest
from unittest.mock import patch

import numpy as np
import torch

from audit import HERE, anchors, exact_case, expand, frozen, frozen_grid, layout
from demo import codec, decode
from graph import anchor_weights, center, certificate, counts, cycle_basis, design, split_error
from model import CapsuleJEPA, hard_bits, pack, unpack
from transfer import extrapolate, splits, summary, transfer
from writer import omission_audit, solve_constraints, writer_floor
from selection import completion_average, evaluate, open_signs, seal_signs


class Packets(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.net = CapsuleJEPA.quadratic()
        self.body, self.support = torch.randn(2, 4, 2, 25)
        self.command = torch.tensor([[.24], [.42], [.6], [.42]])

    def test_roundtrip(self):
        for size in (1, 2, 7, 8, 9, 16, 29):
            bits = hard_bits(torch.randn(33, size))
            self.assertTrue(torch.equal(unpack(pack(bits), size), bits))
        with self.assertRaises(ValueError):
            unpack(torch.tensor([[128]], dtype=torch.uint8), 3)
        with self.assertRaises(ValueError):
            pack(torch.zeros(1, 3))

    def test_independent_bytes(self):
        b = self.net.seal("body", self.body)
        s = self.net.seal("support", self.support)
        self.assertEqual((b.dtype, b.shape), (torch.uint8, (4, 2)))
        self.assertTrue(torch.equal(b[:1], self.net.seal("body", self.body[:1])))
        self.assertTrue(torch.equal(s.flip(0), self.net.seal("support", self.support.flip(0))))
        actual = self.net.predict(b, s, self.command)
        expected = self.net.opening(self.net._write("body", self.body)[0],
                                    self.net._write("support", self.support)[0], self.command)
        torch.testing.assert_close(actual, expected)
        self.assertFalse(actual.requires_grad)
        self.assertEqual(sum(p.numel() for p in self.net.parameters() if p.requires_grad), 49744)
        with self.assertRaises(ValueError):
            self.net.seal("support", self.support * float("nan"))

    def test_bilinear_identity(self):
        op = self.net.opening
        b, s = hard_bits(torch.randn(2, 2, 16))
        q = torch.tensor([[.42]])
        y = op(b[[0, 0, 1, 1]], s[[0, 1, 0, 1]], q.expand(4, 1))
        left = op.expand("body", b)
        right = op.expand("support", s)
        kernel = op.kernel(q).view(17, 17, -1)
        expected = torch.einsum("i,ijd,j->d", left[0]-left[1], kernel, right[0]-right[1])
        torch.testing.assert_close(y[0]-y[1]-y[2]+y[3], expected, atol=2e-6, rtol=2e-5)

    def test_two_bit_equality_realized(self):
        op = CapsuleJEPA(bits=2, pairs=((0, 1),), latent=1).opening
        bits = torch.tensor(list(product((-1., 1.), repeat=2)))
        with torch.no_grad():
            op.kernel[-1].weight.zero_()
            op.kernel[-1].bias.copy_(torch.diag(torch.tensor([0., 1., 1., 1.])).flatten())
        y = op(bits.repeat_interleave(4, 0), bits.repeat(4, 1), torch.ones(16, 1))
        torch.testing.assert_close(y.view(4, 4), 4 * torch.eye(4) - 1)

    def test_teacher_and_gradients(self):
        edges = torch.tensor(list(product(range(4), repeat=2)))
        future = torch.randn(16, 25, requires_grad=True)
        basis = torch.from_numpy(cycle_basis(edges.numpy()))
        loss = self.net.losses(self.body, self.support, edges, torch.tensor(.42), future, basis)
        self.assertGreater(loss["cycle"].item(), 0.)
        (loss["edge"] + loss["cycle"]).backward()
        self.assertIsNone(future.grad)
        self.assertTrue(all(p.grad is None for p in self.net.teacher.parameters()))
        for name, p in self.net.named_parameters():
            if p.requires_grad:
                self.assertTrue(torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0, name)
        before = next(self.net.teacher.parameters()).clone()
        with torch.no_grad():
            next(self.net.encoder.parameters()).add_(1.)
        self.net.update_teacher(.75)
        torch.testing.assert_close(next(self.net.teacher.parameters()), before + .25)
        terms = self.net.losses(self.body, self.support, edges[:4], torch.tensor(.42),
                                future[:4], torch.empty(4, 0))
        self.assertIsNone(terms["cycle"])
        with self.assertRaises(ValueError):
            self.net.losses(self.body, self.support, edges, self.command, future, basis)


class Algebra(unittest.TestCase):
    def test_rank_and_independent_swaps(self):
        for b in (1, 2, 3):
            bits = np.array(list(product((-1., 1.), repeat=b)))
            n = len(bits)
            target = n * np.eye(n) - 1
            residual = target - bits @ bits.T
            brute = np.mean([(residual[i, j]-residual[i, k]-residual[l, j]+residual[l, k])**2
                             for i, j, l, k in product(range(n), repeat=4)])
            self.assertAlmostEqual(brute, 4*(n-1-b))
        self.assertAlmostEqual(exact_case()["one_product"]["total"], 0.)

    def test_projection_with_collisions(self):
        rng = np.random.default_rng(42)
        b, s = rng.choice([-1, 1], size=(2, 12, 2))
        y = rng.normal(size=(12, 12))
        losses = split_error(y, b, s, b, s, b @ s.T)
        self.assertAlmostEqual(sum(losses[k] for k in ("writing", "opening", "fitting")),
                               losses["total"])
        self.assertTrue(all(v > 0 for v in losses.values()))
        with self.assertRaises(ValueError):
            split_error(y, b, s, np.eye(12), s, b @ s.T)
        with self.assertRaises(ValueError):
            split_error(y, b, s, b, s, y)

    def test_forest_and_rank_deficiency(self):
        stars = [(0, 0), (0, 1), (1, 2), (1, 3)]
        self.assertEqual(counts(stars)["cycles"], 0)
        self.assertEqual(certificate(cycle_basis(stars), np.ones((4, 1)), [4])["status"],
                         "unsupported")
        with self.assertRaises(ValueError):
            cycle_basis(stars + stars)
        edges = list(product(range(2), repeat=2))
        u = cycle_basis(edges)
        z = design([[1, 1], [-1, 1]], [[1], [-1]], edges)
        d = np.array([4., 4.])
        c = certificate(u, z, d)
        self.assertEqual(c["status"], "unsupported")
        np.testing.assert_allclose(u.T @ z @ c["invisible"], 0., atol=1e-10)
        self.assertGreater(d @ c["invisible"], 1.)
        self.assertEqual(certificate(u, z, np.zeros(2))["status"], "vacuous")

    def test_witness_noise_and_basis_rotation(self):
        b = np.array(list(product((-1., 1.), repeat=2)))
        edges = list(product(range(4), repeat=2))
        u = cycle_basis(edges)
        z = design(b, b, edges)
        d = np.kron(b[0]-b[3], b[2]-b[3])
        rng = np.random.default_rng(9)
        rot = np.linalg.qr(rng.normal(size=(9, 9)))[0]
        c = certificate(u, z, d)
        self.assertEqual((c["status"], c["rank"]), ("supported", 4))
        w = c["weights"]
        np.testing.assert_allclose(w, certificate(u @ rot, z, d)["weights"], atol=1e-12)
        theta = rng.normal(size=4)
        y = z @ theta + np.repeat(rng.normal(size=4), 4) + np.tile(rng.normal(size=4), 4)
        self.assertAlmostEqual(w @ y, d @ theta)
        self.assertAlmostEqual(w @ (y + w/c["gain"]) - d @ theta, c["gain"])
        np.testing.assert_allclose(u @ u.T @ y, center(y.reshape(4, 4)).ravel(), atol=1e-12)

    def test_grid_witness_is_optimal(self):
        rng = np.random.default_rng(99)
        b, s = rng.normal(size=(6, 3)), rng.normal(size=(5, 2))
        left, right = rng.normal(size=3), rng.normal(size=2)
        edges = list(product(range(len(b)), range(len(s))))
        generic = certificate(cycle_basis(edges), design(b, s, edges), np.kron(left, right))
        w = np.outer(anchor_weights(b, left), anchor_weights(s, right))
        self.assertEqual(generic["rank"], 6)
        np.testing.assert_allclose(w.ravel(), generic["weights"], atol=1e-10)
        with self.assertRaises(ValueError):
            anchor_weights(np.ones((4, 2)), np.ones(2))
        info = anchors()
        self.assertAlmostEqual(info["balanced"]["gain"], 2.)
        self.assertAlmostEqual(info["single_flip"]["gain"], 272.)

    def test_long_cycle(self):
        edges = [(0, 0), (0, 1), (1, 1), (1, 2), (2, 2), (2, 0)]
        self.assertEqual(cycle_basis(edges).shape, (6, 1))
        np.testing.assert_allclose(np.abs(cycle_basis(edges)), 1/np.sqrt(6))


class Writing(unittest.TestCase):
    def test_three_way_obstruction(self):
        f = np.array([[[0., 1., 2.], [2., 0., 1.], [1., 2., 0.]]])
        pairwise = np.ptp(f[..., :, None] - f[..., None, :], axis=1).max() / 2
        self.assertAlmostEqual(pairwise, 1.5)
        self.assertAlmostEqual(writer_floor(f, [0, 0, 0], [0, 1, 2])[0], 2.)
        self.assertAlmostEqual(writer_floor(f, [0, 1, 2], [0, 1, 2])[0], 0.)

    def test_asymmetric_roles(self):
        f = np.array([[[2., 4., 4.], [7., 9., 9.]], [[1., 4., 4.], [0., 3., 3.]]])
        self.assertAlmostEqual(writer_floor(f, [0, 0], [0, 1, 1])[0], 0.)
        self.assertAlmostEqual(writer_floor(f, [0, 1], [0, 0, 0])[0], 3.)

    def test_against_all_simple_cycles(self):
        rng = np.random.default_rng(23)
        for n in range(1, 7):
            w = rng.normal(size=(5, n, n))
            exact = np.maximum.reduce([
                w[:, cycle, cycle[1:] + cycle[:1]].mean(-1)
                for k in range(1, n+1) for cycle in permutations(range(n), k)])
            floor, g = solve_constraints(w)
            np.testing.assert_allclose(floor, exact, atol=1e-12)
            self.assertTrue(np.all(g[:, None, :] - g[:, :, None] >=
                                   w - floor[:, None, None] - 1e-11))

    def test_tight_completion_bound(self):
        f = np.array([[[1., 0., 0., 1.], [0., 0., 1., 1.]]])
        best, _ = writer_floor(f, [0, 0], [0, 0, 1, 1])
        averages = f.reshape(2, 2, 2).mean((0, 2)).repeat(2)
        self.assertAlmostEqual(best, 1.)
        self.assertAlmostEqual(np.ptp(f - averages, axis=2).max(), 1.5 * best)

    def test_five_bit_reader(self):
        with np.load(HERE.parent / "shared.npz") as archive:
            p = dict(archive)
        signs = np.array(list(product((-1., 1.), repeat=6)))
        for k, q in enumerate((.24, .42, .60)):
            _, x = frozen_grid(p, signs, 1., k)
            for i, j in ((4, 4), (4, 5), (5, 5), (0, 1)):
                avg = completion_average(x[..., 0], i, j)
                b = seal_signs(signs[12], i)
                s = seal_signs(signs[21], j)
                self.assertEqual(len(b), 1)
                self.assertEqual(b, seal_signs(signs[12 ^ (1 << (5-i))], i))
                prediction = open_signs(p, b, s, (i, j), 1., q)
                self.assertAlmostEqual(avg[12, 21], prediction[9], delta=2e-5)
                with self.assertRaises(ValueError):
                    open_signs(p, bytes([32]), s, (i, j), 1., q)

    def test_crossed_selection(self):
        archive = json.loads((HERE / "selection.json").read_text())
        for new, old in zip(evaluate(), archive, strict=True):
            self.assertEqual((new["radius"], new["speed"]), (old["radius"], old["speed"]))
            for arm, scores in new["choices"].items():
                expected = old["choices"][arm]
                self.assertEqual(scores["drop"], expected["drop"])
                for key in ("floor", "maximum", "rms"):
                    self.assertAlmostEqual(scores[key], expected[key], delta=1e-4)
                self.assertLessEqual(scores["maximum"], 1.5 * scores["floor"] + 1e-8)

    def test_omissions(self):
        archived = json.loads((HERE / "writer.json").read_text())
        for new, old in zip(omission_audit(), archived, strict=True):
            self.assertEqual(new["radius"], old["radius"])
            np.testing.assert_allclose(new["errors"], old["errors"], atol=1e-4, rtol=2e-5)


class Checks(unittest.TestCase):
    def test_layout_without_physics(self):
        with patch("experiment.simulate", side_effect=AssertionError), \
                patch("experiment.integrate", side_effect=AssertionError):
            info = layout()
        self.assertEqual(info["original"]["cycles"], 0)
        self.assertEqual(info["proposed"]["cycles"], 574)
        self.assertEqual(info["proposed"]["edges"], info["original"]["edges"])
        self.assertEqual(info, json.loads((HERE / "checks.json").read_text())["layout"])

    def test_vectorized_old_predictor(self):
        with np.load(HERE.parent / "shared.npz") as archive:
            p = dict(archive)
        signs = np.array(list(product((-1., 1.), repeat=6)))
        for i, speed in enumerate((.24, .42, .60)):
            _, x = frozen_grid(p, signs, 1., i)
            b, s = (codec(p, role) for role in ("body", "support"))
            body = b.seal(b.mean + signs[[11]] * b.sd @ b.axes).tobytes().hex()
            support = s.seal(s.mean + signs[[39]] * s.sd @ s.axes).tobytes().hex()
            self.assertAlmostEqual(x[11, 39, 0], decode(p, body, support, speed)[9], delta=2e-5)

    def test_high_order_alias(self):
        bits = np.array(list(product((-1., 1.), repeat=6)))
        phi = expand(bits, combinations(range(6), 2))
        even = bits.prod(1) > 0
        # A fourth-order term equals the complementary pair on even codes only.
        fourth = bits[:, :4].prod(1)
        self.assertTrue(np.all(fourth[even] == phi[even, -1]))
        self.assertTrue(np.all(fourth[~even] == -phi[~even, -1]))
        for _, _, (b, s) in splits(bits):
            for m in (b, s):
                self.assertEqual(np.linalg.matrix_rank(phi[m] - phi[m].mean(0)), 21)
            table = (phi @ phi.T)[..., None]
            forecast = extrapolate(table[b][:, s], (phi, phi), (b, s))
            np.testing.assert_allclose(forecast[..., 0], center(table[~b][:, ~s, 0]), atol=1e-10)

    def test_materialized_opening(self):
        from bind import demo
        rows = json.loads((HERE / "transfer.json").read_text())["rows"]
        expected = [r["latent"]["shared_6"] for r in rows if r["split"] == "parity"
                    and r["radius"] == 1 and r["fold"] == 0]
        np.testing.assert_allclose(demo(), expected, atol=1e-6)

    def test_reproduce_archived_numbers(self):
        def compare(a, b):
            if isinstance(a, list):
                self.assertEqual(len(a), len(b))
                for x, y in zip(a, b):
                    compare(x, y)
            elif isinstance(a, dict):
                self.assertEqual(a.keys(), b.keys())
                for k, v in a.items():
                    compare(v, b[k])
            elif isinstance(a, float):
                self.assertAlmostEqual(a, b, delta=2e-5)
            else:
                self.assertEqual(a, b)
        with patch("experiment.simulate", side_effect=AssertionError):
            checks = json.loads((HERE / "checks.json").read_text())
            compare(frozen(), checks["frozen"])
            compare(exact_case(), checks["exact"])
            compare(anchors(), checks["anchors"])
            rows = transfer()
            compare(dict(summary=summary(rows), rows=rows),
                    json.loads((HERE / "transfer.json").read_text()))


if __name__ == "__main__":
    unittest.main()
