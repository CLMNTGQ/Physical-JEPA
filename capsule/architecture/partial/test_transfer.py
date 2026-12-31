"""Independent checks for the crossing theorem, PyTorch term and pilot correction."""
import json
import unittest

import numpy as np
import torch

from bridge import (DOUBLE, E, FULL, G, OBS, P, S, T, audit, bridge, graph_ok,
                    missing_rank, solve)
from cross_seal import ARMS, DESIGN, forecast, fresh, identity, sources
from geometry import KNOTS, X
from latent import MissingBlock, bit_margin, separation_loss, transfer
from model import CapsuleJEPA
from pilot_replay import reproduce
from sources import Frozen, HERE
from stability import explicit_map, verify


class CrossingTests(unittest.TestCase):
    def test_graph_classification(self):
        report = json.loads(json.dumps(audit()))
        self.assertEqual(report, DESIGN)
        self.assertEqual((report["subsets"], report["full_rank"]), (8008, 4048))
        self.assertEqual(report["gains"][str(round(np.sqrt(28), 10))], 16)

    def test_rank_and_witness(self):
        for arm, expected in (("diagonal", 9), ("deficient", 1), ("chosen", 0), ("complete", 0)):
            a = ARMS[arm]
            ix = np.r_[OBS, S[a]]
            self.assertFalse(np.intersect1d(ix, T).size)
            self.assertEqual(missing_rank(ix), expected)
            if expected:
                # A nonzero unobserved direction makes opposite worlds.
                _, s, v = np.linalg.svd(FULL[ix], full_matrices=True)
                ns = v[(s > 1e-10).sum():].T
                h = DOUBLE @ FULL[T] @ ns
                candidate = ns @ h[np.argmax(np.linalg.norm(h, axis=1))]
                delta = FULL @ (.05*candidate/np.linalg.norm(candidate))
                np.testing.assert_allclose(delta[ix], 0, atol=1e-12)
                self.assertGreater(abs(DOUBLE @ delta[T]).max(), 1e-4)
                with self.assertRaises(ValueError):
                    bridge(a)
            else:
                op = bridge(a)
                np.testing.assert_allclose(op @ FULL[ix], FULL[T], atol=1e-11)
                np.testing.assert_allclose(DOUBLE @ solve(a)[T], DOUBLE @ op, atol=1e-11)

    def test_analytic_stability_and_tight_noise(self):
        for n in range(4, 11):
            self.assertAlmostEqual(verify(n)["squared_gain"], 12+4*n)
        op = explicit_map(4)
        np.testing.assert_allclose(op, bridge(ARMS["chosen"]), atol=1e-12)
        w = DOUBLE @ op
        v = w[np.argmax(np.linalg.norm(w, axis=1))]
        v /= np.linalg.norm(v)
        self.assertAlmostEqual(np.max(abs(DOUBLE @ op @ v)), np.sqrt(28))

    def test_all_permutations_of_isolated_corner(self):
        for i in range(4):
            for j in range(4):
                a = [4*r+s for r in range(4) for s in range(4) if (r == i) == (s == j)]
                self.assertTrue(graph_ok(a))
                self.assertAlmostEqual(np.max(np.linalg.norm(DOUBLE @ bridge(a), axis=1)), np.sqrt(28))

    def test_constant_direction_on_balanced_forest(self):
        # Two balanced components, each with a matching. Missing uniform
        # margins are possible, so acyclicity alone is insufficient.
        missing = [0,1,5,10,11,15]
        take = np.delete(np.arange(16), missing)
        self.assertFalse(graph_ok(take))
        self.assertEqual(missing_rank(np.r_[OBS, S[take]]), 1)
        with self.assertRaises(ValueError):
            bridge([0, 0])

    def test_exclusion_and_seeds(self):
        self.assertEqual(identity(fresh(13007)), "equal_13007")
        self.assertEqual(identity(fresh(13107)), "scaled_13107")
        for arm, n in zip(ARMS, (32,42,42,48)):
            w, calls = fresh(13104), []
            class Check:
                def read(self, indices, commands):
                    if np.intersect1d(T, indices).size:
                        raise ValueError("target pair access")
                    calls.append(len(indices)*len(commands))
                    return w.read(indices, commands)
            forecast(Check(), arm)
            self.assertEqual(sum(calls), 3*n+12*(arm != "complete"))

    def test_interaction_identity_and_violation(self):
        # The unobserved block can carry any extra centered interaction.
        low = FULL @ np.random.default_rng(116).normal(size=(42, 3))
        np.testing.assert_allclose(P @ (low[E]+low[G]+low[S]+low[T]), 0, atol=1e-11)
        mis = low.copy()
        mis[T] += P[:, :3]
        np.testing.assert_array_equal(low[np.r_[OBS, S]], mis[np.r_[OBS, S]])
        self.assertGreater(abs(DOUBLE @ (mis[T]-low[T])).max(), .9)
        self.assertGreater(np.linalg.norm(P @ (mis[E]+mis[G]+mis[S]+mis[T])), .1)

    def test_retrospective_stress_and_hold(self):
        counts = json.loads((HERE/"crossing_results.json").read_text())
        stats = json.loads((HERE/"stress.json").read_text())
        for row in counts["records"][24:]:
            rec = stats["records"][row["name"]]
            for k, arm in (("chosen","chosen"),("control","deficient")):
                self.assertAlmostEqual(rec[k],row["scores"][arm]["center"]["middle"]["worst"])
        self.assertEqual(stats["by_family"]["interventions"]["optimal"]["below_control"], 12)
        self.assertLess(counts["synthetic"]["outcomes"]["chosen"]["center"]["middle"]["max"],1e-8)

    def test_pilot_batch_invariance(self):
        p = next(w for w in sources() if isinstance(w,Frozen))
        for role in ("body", "support"):
            whole = p.axis(np.arange(8), role)
            for n in range(1, 21):
                ids = np.arange(n) % 8
                np.testing.assert_array_equal(p.axis(ids, role), whole[ids])
        self.assertEqual(json.loads(json.dumps(reproduce(p))),
                         json.loads((HERE/"correction.json").read_bytes()))


class LatentTests(unittest.TestCase):
    def test_varying_shape_and_gradients(self):
        x = torch.randn(2, 42, 3, dtype=torch.double, requires_grad=True)
        a = transfer(x[:,:16].reshape(2,4,4,3), x[:,16:32].reshape(2,4,4,3),
                     x[:,32:41].reshape(2,3,3,3), x[:,41:].reshape(2,1,1,3))
        b = MissingBlock()(x)
        torch.testing.assert_close(a.reshape(2,16,3), b)
        torch.testing.assert_close(torch.autograd.grad(a.square().sum(), x)[0],
                                   torch.autograd.grad(b.square().sum(), x)[0])
        with self.assertRaises(ValueError):
            MissingBlock()(x[:,1:])

    def training_example(self, seed):
        torch.manual_seed(seed)
        p = CapsuleJEPA.quadratic(bits=5, rank=4, latent=4).double()
        # Even if the caller enables gradients on the teacher, the target
        # computation is detached from both the encoder copy and futures.
        p.teacher.requires_grad_(True)
        x = torch.randn(8, 2, 25, dtype=torch.double)
        y = torch.randn_like(x)
        target = torch.randn(42, 25, dtype=torch.double, requires_grad=True)
        t = MissingBlock()
        terms = t.terms(p, x, y, torch.tensor(.25, dtype=x.dtype), target,
                        radius=0., tolerance=0.)
        return p, x, y, target, t, terms

    def test_teacher_cannot_receive_gradient(self):
        p, x, y, target, t, terms = self.training_example(85881)
        terms["interaction"].backward()
        self.assertIsNone(target.grad)
        self.assertTrue(all(v.grad is None for v in p.teacher.parameters()))
        for part in (p.encoder, p.heads["body"], p.heads["support"], p.opening.kernel):
            self.assertGreater(sum(float(v.grad.norm()) for v in part.parameters()), 0)
        with self.assertRaises(ValueError):
            t.loss(p, x, y, torch.tensor(.25, dtype=x.dtype), target[:41])

    def test_preserve_first_gradient_failure_and_repair(self):
        p, x, y, target, t, terms = self.training_example(85879)
        terms["interaction"].backward(retain_graph=True)
        self.assertEqual(p.seal("body", x)[t.held//8].unique().numel(), 1)
        self.assertLess(float(p.heads["support"].weight.grad.norm()), 1e-12)
        p.zero_grad(set_to_none=True)
        terms["separation"].backward()
        for role in ("body", "support"):
            self.assertGreater(float(p.heads[role].weight.grad.norm()), .1)
        self.assertIsNone(target.grad)
        self.assertTrue(all(v.grad is None for v in p.teacher.parameters()))

    def test_both_sides_dead_and_tie_break(self):
        from model import hard_bits
        b, s = [torch.zeros(4, 5, dtype=torch.double, requires_grad=True) for _ in range(2)]
        truth = torch.zeros(36, 4, dtype=torch.double, requires_grad=True)
        with torch.no_grad():
            truth[3, 0] = 2.
        z = hard_bits(b) @ hard_bits(s).T
        pred = torch.tensor(DOUBLE) @ z.reshape(16)
        raw = (pred-truth[:, 0]).square().sum()
        raw.backward()
        for t in (b, s):
            self.assertEqual(float(t.grad.norm()), 0.)
        truth.grad = None
        loss = separation_loss(b, s, truth, radius=1., tolerance=.99)
        self.assertAlmostEqual(float(loss.detach()), 2.)
        loss.backward()
        self.assertIsNone(truth.grad)
        with torch.no_grad():
            for t in (b, s):
                self.assertAlmostEqual(float(t.grad.norm()), np.sqrt(2))
                t.sub_(t.grad)
                self.assertEqual(torch.unique(hard_bits(t), dim=0).size(0), 2)
        self.assertEqual(float(separation_loss(b,s,truth,radius=1.,tolerance=.99).detach()), 0.)

    def test_margin_orientations_and_abstention(self):
        for x in (-5., -.5, 0., 1., 5.):
            a = torch.full((4,), x, requires_grad=True)
            b = torch.full((4,), x, requires_grad=True)
            cost = bit_margin(a, b)
            cost.backward()
            self.assertGreaterEqual(float((a.grad-b.grad).abs().max()), 2.)
        a, b = torch.tensor([2., .2]), torch.tensor([-1., .3])
        self.assertEqual(float(bit_margin(a, b)), 0.)
        z = torch.ones(36, 1)
        x = torch.ones(4, 3, requires_grad=True)
        for radius in (1., float("inf"), torch.ones(36)):
            c = separation_loss(x, x, z, radius=radius, tolerance=0.)
            self.assertEqual(float(c.detach()), 0.)
        with self.assertRaises(ValueError):
            separation_loss(x, x, z, radius=-1., tolerance=0.)

    def test_observed_only_on_fresh_initializations(self):
        from gradients import run
        report = run()
        for row in report.values():
            for case in row["rows"]:
                self.assertEqual(any(case["collision"]), min(case["raw"]) < 1e-10)
            self.assertEqual(row["counts"]["with_margin"], 0)
        self.assertEqual(report["5"]["counts"]["collision"], 21)
        self.assertEqual(report["16"]["counts"]["collision"], 0)

    def test_full_rank_teacher_with_no_interactions(self):
        # Full covariance on a uniform grid, all mixed effects identically zero.
        u = np.repeat(X, 8, axis=0)
        v = np.tile(X, (8, 1))
        z = np.column_stack((u, v))
        np.testing.assert_array_equal(z.T @ z/64, np.eye(6))
        np.testing.assert_array_equal(DOUBLE @ z[T], 0)
        out = MissingBlock()(torch.tensor(z[np.r_[OBS, S[ARMS["chosen"]]]],dtype=torch.double))
        np.testing.assert_allclose(DOUBLE @ out.numpy(), 0, atol=1e-11)
        # A true interaction on the same objects remains possible.
        self.assertGreater(abs(DOUBLE @ (u[T, 0]*v[T, 0])).max(), 0)


if __name__ == "__main__":
    unittest.main()
