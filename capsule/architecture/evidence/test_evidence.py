"""Independent identities, input-boundary checks, attacks on assumptions and replay."""
from itertools import product
import json
import unittest

import numpy as np
import torch

from bounds import CompletionOpening, MeanOpening, completions
from certificate import anchor_region, declare, feasible, gain
from design import (BLIND, CHECKS, COMMANDS, CORE, EQUAL, HIGH, KNOTS, LOW, OBS, PHI,
                    QUAD, RADIUS, ROWS, Z, contrasts, directions, fit, gamma, lagrange,
                    loadings, panel, predict)
from evaluate import pool
from frozen import (archive, assignment_table, cells, complete, packet,
                    run as frozen_run)
from model import CapsuleJEPA, pack
from opening import write
from predict import HERE, PLAN, collect, prepare, rows
from systems import LAWS, SEEDS, World, make_world
from verify_opening import frozen_check, one_check


def saved(stem):
    return json.loads((HERE/(stem+".json")).read_text())


class Assumptions(unittest.TestCase):
    def test_allowed_pairs_only(self):
        d = panel()
        score = set(map(tuple, d["score"]))
        validation = set(map(tuple, d["validation"]))
        known = set(map(tuple, OBS))
        self.assertEqual((len(known), len(score), len(validation)), (512, 256, 4))
        for name in PLAN:
            anchors = set(map(tuple, rows(d, name)))
            blocks = (known, score, validation, anchors)
            self.assertEqual(sum(map(len, blocks)), len(set.union(*blocks)))
            calls = []
            def lookup(p, q):
                calls.append((set(map(tuple, p)), tuple(q)))
                return np.zeros((len(q), len(p)))
            collect(lookup, d, name)
            self.assertEqual(calls, [(anchors, (0.,)), (validation, tuple(CHECKS))])

    def test_orthogonality_and_dimensions(self):
        self.assertEqual((CORE.sum(), QUAD.sum(), len(BLIND)), (156, 256, 9))
        np.testing.assert_array_equal(ROWS.T @ ROWS, 512*np.eye(386))
        np.testing.assert_array_equal(HIGH.T @ HIGH, 32*np.eye(9))
        np.testing.assert_array_equal(LOW.T @ LOW, 32*np.eye(9))
        self.assertTrue(np.all(~QUAD[BLIND]))
        self.assertTrue(np.all(EQUAL[OBS[:, 0], OBS[:, 1]]))
        x = PHI[:, :, BLIND]
        high = Z[:, :4].prod(1)[:, None, None]*HIGH[None]
        np.testing.assert_array_equal(x[EQUAL], high[EQUAL])
        np.testing.assert_array_equal(x[~EQUAL], -high[~EQUAL])

    def test_hidden_sign_observability(self):
        d = panel()
        extra = directions(d["anchors"])
        self.assertEqual(np.linalg.matrix_rank(extra), 9)
        self.assertEqual(np.linalg.matrix_rank(directions(d["repeated"])), 1)
        for double in (True, False):
            h = contrasts(loadings(d["score"], COMMANDS), double)
            self.assertEqual(np.linalg.matrix_rank(h), 9)

    def test_twins_all_commands_and_effect_reversal(self):
        d = panel()
        q = np.linspace(-1, 1, 11)
        for seed in SEEDS:
            local = make_world(seed, "local")
            aligned = make_world(seed, "aligned")
            np.testing.assert_allclose(local.read(OBS, q), aligned.read(OBS, q), atol=1e-12)
            x = contrasts(local.read(d["score"], q))
            z = contrasts(aligned.read(d["score"], q))
            self.assertTrue((x*z < 0).any())
            for law in LAWS:
                beta = make_world(seed, law).beta
                self.assertLessEqual(np.linalg.norm(beta), RADIUS)
                self.assertLessEqual(np.max(abs(.1*Z[:, 0]*Z[:, 4]+HIGH @ beta)), .94)

    def test_independent_conditional_mean(self):
        p = panel()["score"]
        q = np.array([-.91, -.324, .644, .933])
        for law in LAWS:
            w = make_world(9103, law)
            unobserved = w.read(p, q)
            a = fit(w.read(OBS, KNOTS))
            center = predict(a, p, q)["full"]
            np.testing.assert_allclose(unobserved, center+loadings(p, q) @ w.beta, atol=1e-12)

    def test_order_and_sampling_of_differences(self):
        y = np.random.default_rng(907).normal(size=(2, 256))
        for double in (False, True):
            x = contrasts(y, double)
            self.assertEqual(x.size, 13440 if double else 1792)
            cells = y.reshape(2, 2, 16, 8)
            c = cells-cells.mean(3, keepdims=True)
            expected = (2*8/7)*np.mean(c*c)
            if double:
                v = c-c.mean(2, keepdims=True)
                expected = 4*16/15*8/7*np.mean(v*v)
            self.assertAlmostEqual(np.mean(x*x), expected)

    def test_model_rejection(self):
        d = panel()
        read = make_world(9101, "local").read
        with self.assertRaises(ValueError):
            lagrange([1.01])
        y = read(OBS, KNOTS)
        y[0, 3] += .1
        with self.assertRaises(ValueError):
            fit(y)
        readers = fit(read(OBS, KNOTS))
        a, val = collect(read, d, "nine")
        val[0, 0] += .01
        blocked = prepare(readers, d, "nine", a, val)
        self.assertFalse(blocked.accepted)
        self.assertEqual(blocked.signed_choices["signed"].any(), False)
        with self.assertRaises(ValueError):
            MeanOpening(readers["full"][1], blocked.region, blocked.accepted)

    def test_anchor_consistency(self):
        d = panel()
        z = np.zeros(9)
        with self.assertRaises(ValueError):
            anchor_region(d["repeated"], z, np.arange(9))
        with self.assertRaises(ValueError):
            feasible(np.eye(9), .5*np.ones(9))
        with self.assertRaises(ValueError):
            feasible(np.eye(9), z, bound=-.1)
        with self.assertRaises(ValueError):
            declare(0., -.1)
        np.testing.assert_array_equal(declare([1, 0, -1, 1.5], [1, 0, 0, 1]), [0, 0, -1, 1])


class Sharpness(unittest.TestCase):
    def test_attained_endpoints_at_all_ranks(self):
        d = panel()
        w = make_world(9110, "independent")
        rng = np.random.default_rng(791)
        for plan in PLAN:
            a = directions(rows(d, plan))
            b = a @ w.beta
            r = feasible(a, b)
            v = rng.normal(size=9)
            mid, half = r.interval(np.array(.7), v)
            for sign in (-1, 1):
                u = r.witness(v, sign)
                self.assertLessEqual(np.linalg.norm(u), RADIUS+1e-12)
                np.testing.assert_allclose(a @ u, b, atol=1e-12)
                self.assertAlmostEqual(.7+v @ u, mid+sign*half)
                # Change the free polynomial to preserve every fitting value.
                co = w.polynomial.copy()
                co[:, BLIND] += gamma(KNOTS)[:, None]*(w.beta-u)
                other = World(co, u)
                np.testing.assert_allclose(other.read(OBS, KNOTS), w.read(OBS, KNOTS), atol=1e-12)
                np.testing.assert_allclose(other.read(rows(d, plan), [0]),
                                           w.read(rows(d, plan), [0]), atol=1e-12)

    def test_gain_and_prior_radius(self):
        # Full complementary half reproduces the factor 8 from Proposition 13.
        rng = np.random.default_rng(78)
        pts = np.argwhere(~EQUAL)
        h = directions(pts)
        x, y = rng.normal(size=(2, 9))
        region = feasible(np.empty((0, 9)), np.empty(0))
        v = h @ y
        u = h @ x
        # Complete 16 by 16 rectangles with replacement double the loss for a swap.
        mid, half = gain(region, np.sqrt(2)*v, np.sqrt(2)*u,
                         np.sqrt(2)*u, -2*np.sqrt(2)*h)
        self.assertAlmostEqual(mid, 2*np.sum((x-y)**2))
        self.assertAlmostEqual(half, 8*RADIUS*np.linalg.norm(x-y))
        self.assertAlmostEqual(mid/(half/RADIUS), np.linalg.norm(x-y)/4)

    def test_gain_bounds_with_real_masks(self):
        p = panel()["score"]
        w = make_world(9107, "opposed")
        pred = predict(fit(w.read(OBS, KNOTS)), p, COMMANDS)
        a = directions(panel()["anchors"][:3])
        r = feasible(a, a @ w.beta)
        for double in (False, True):
            u, v, f = (contrasts(pred[k], double) for k in ("selected", "quadratic", "full"))
            h = contrasts(loadings(p, COMMANDS), double)
            c, t = gain(r, v, u, f, h)
            for side in (-1, 1):
                b = r.witness((u-v) @ h, side)
                actual = f+h @ b
                self.assertAlmostEqual(np.mean((actual-v)**2-(actual-u)**2), c+side*t)

    def test_nonlocal_directions_can_escape_the_veto(self):
        d = panel()
        w = make_world(9101, "local")
        a = directions(np.vstack([d["repeated"], d["validation"]]))
        r = feasible(a, np.zeros(len(a)))
        b = r.null[:, 0]*.24
        coeff = w.polynomial.copy()
        coeff[:, BLIND] -= gamma(KNOTS)[:, None]*b
        twin = World(coeff, b)
        for p in (OBS, d["validation"], d["repeated"]):
            np.testing.assert_allclose(twin.read(p, KNOTS), w.read(p, KNOTS), atol=1e-12)
        self.assertGreater(np.max(abs(twin.read(d["score"], COMMANDS)-w.read(d["score"], COMMANDS))), .1)


class Implementation(unittest.TestCase):
    def test_torch_mean_signed_and_double(self):
        d = panel()
        w = make_world(9105, "aligned")
        rd = fit(w.read(OBS, KNOTS))
        codes = pack(torch.tensor(Z))
        z = d["score"].reshape(2, 16, 8, 2)
        q = torch.tensor([[-.5]], dtype=torch.double)
        for plan in PLAN:
            f = prepare(rd, d, plan, *collect(w.read, d, plan))
            mod = MeanOpening(rd["full"][1], f.region, f.accepted)
            i, j = z[0, 0, 0]
            m, n = z[0, 1, 1]
            for metric, other in (("signed", None), ("double", codes[[m]])):
                t = mod(codes[[i]], codes[[j]], codes[[n]], q, other)
                c, r = f.intervals[metric]
                self.assertAlmostEqual(t.lower.item(), c[0]-r[0])
                self.assertAlmostEqual(t.upper.item(), c[0]+r[0])
                self.assertEqual(t.sign.item(), f.signed_choices[metric][0])

    def test_general_packet_inverse(self):
        for d, rules in [(5, [(-1, 2, 2)]), (4, [(1, 2, 3)]),
                         (7, [(0, 1, 2), (-1, 3, 3), (6, 4, 5)])]:
            x = torch.tensor(list(product((-1., 1.), repeat=d)))
            p = write(x, rules)
            xs = completions(p, d, rules)
            self.assertEqual(xs.shape[1], 2**len(rules))
            self.assertTrue((xs == x[:, None]).all(-1).any(1).all())
            self.assertTrue(torch.equal(write(xs.flatten(0, 1), rules),
                                        p.repeat_interleave(2**len(rules), 0)))
            for row in xs[:10]:
                self.assertEqual(len(torch.unique(row, dim=0)), 2**len(rules))

    def test_completion_enumeration(self):
        for k in (1, 2):
            r = one_check(k, 12)
            for z in r.values():
                self.assertLess(z["max_endpoint_error"], 1e-11)
        self.assertLess(frozen_check()["max_endpoint_error"], 1e-11)

    def test_identical_packet_distinct_objects(self):
        src = CapsuleJEPA.quadratic(6).opening.double()
        m = CompletionOpening(src, (-1, 4, 4), (0, 4, 5), torch.ones(16))
        p = pack(torch.tensor(Z))
        q = torch.ones((32, 1))
        s = m(p, p, p, q)
        self.assertTrue((s.sign == 0).all())
        self.assertGreater((s.upper-s.lower).max().item(), 0.)
        with self.assertRaises(ValueError):
            m(p, p, p+32, q)
        with self.assertRaises(ValueError):
            m(p, p, p, q*float("nan"))

    def test_object_order_and_sharing(self):
        rng = np.random.default_rng(12)
        parts = rng.normal(size=(4, 30, 2, 2))
        z = assignment_table(*parts)
        for i, j, s, t in product(range(2), repeat=4):
            ref = parts[0, :, i, s]-parts[2, :, j, s]-parts[1, :, i, t]+parts[3, :, j, t]
            np.testing.assert_allclose(z[:, 2*i+j, 2*s+t], ref)
        # Main effects can be arbitrarily uncertain while their difference is fixed.
        a = np.array([[-2., 4.], [7., 13.]])[None]
        example = assignment_table(a+1, a, a, a)
        np.testing.assert_array_equal(example, 1.)

    def test_grid_codec(self):
        p = packet(Z)
        for role, rule in (("body", (-1, 4, 4)), ("support", (0, 4, 5))):
            a = complete(p, role)
            expected = write(torch.tensor(a.reshape(64, 6)), rule)
            np.testing.assert_array_equal(expected[:, 0].numpy(), np.repeat(p, 2))
        with self.assertRaises(ValueError):
            complete(p+32, "support")

    def test_single_pair_replay(self):
        p = archive(HERE.parents[1]/"shared.npz")
        x = packet(Z)
        z = cells(p, .5, x, x[::-1], .23)
        for i in range(len(x)):
            np.testing.assert_allclose(z[i], cells(p, .5, x[[i]], x[::-1][[i]], .23)[0], atol=1e-11)


class Results(unittest.TestCase):
    def test_accounting(self):
        r = saved("results")
        self.assertEqual(len(r["records"]), 240)
        self.assertTrue(r["outside_family"]["wrong"])
        for plan in PLAN:
            a = pool([x for x in r["records"] if x["plan"] == plan])
            for metric, n in (("signed", 86016), ("double", 645120)):
                t = a[metric]
                self.assertEqual(t["n"], n)
                self.assertEqual(t["positive"]+t["negative"]+t["abstained"], n)
                self.assertEqual(t["wrong"]+t["misses"]+t["gain"]["wrong"]+t["gain"]["misses"], 0)
                if plan == "nine":
                    self.assertLess(t["rmse"]["full_updated"], 1e-10)
                    self.assertEqual(t["max_radius"], 0.)
                if plan == "repeat":
                    self.assertGreater(t["abstained"], 0)
        self.assertEqual(r["passed_checks"], 240)

    def test_frozen_records(self):
        r = saved("frozen")
        for item in [r["pilot"]]+r["fits"]:
            for a in item["degree_checks"]:
                self.assertFalse(a["admissible"])
            for row in item["cells"]:
                for metric in ("signed", "double"):
                    d = row[metric]
                    self.assertGreaterEqual(d["shared"]["coverage"], d["separate"]["coverage"])
                    for name, result in d.items():
                        self.assertEqual(result["wrong_assignments"], 0)
                        if name.startswith("reveal"):
                            self.assertGreaterEqual(result["coverage"], d["shared"]["coverage"]-1e-12)
        live = frozen_run()["pilot"]["pooled"]
        for k in live:
            for arm, t in live[k].items():
                self.assertEqual(t["abstentions"], r["pilot"]["pooled"][k][arm]["abstentions"])


if __name__ == "__main__":
    unittest.main()
