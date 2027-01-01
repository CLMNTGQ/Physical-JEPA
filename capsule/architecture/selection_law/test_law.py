"""Independent checks for template ambiguity, compression and off-pair scoring."""
from hashlib import sha256
from itertools import product, combinations
import json
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

import boundary
from lock import BASE, files, digest, forecasts
from score_law import (metrics, verify, evaluate, ALL, summary, LAWS, SEEDS, BOUNDS,
                       LAYOUTS, SCENARIOS, JOBS, name)
from worlds import (CAL, NOVEL, KNOTS, QUERIES, PAIR, attributes, calibration, clean_query,
                    sensors, rotation, measured, edges)
from writer import (DIFF, CHOICES, Selector, admissible, bits, choose, contexts, double_change,
                    energy, expand, fit, products, read, ridge, seal, witnesses)


def saved(path):
    return json.loads((BASE/path).read_text())


class EvidenceTests(TestCase):
    def test_p0(self):
        self.assertEqual(boundary.run(), saved("boundary.json"))
        for r in range(2, 6):
            self.assertEqual(boundary.minimax(2, r, 8, "before"), 0.)
            self.assertEqual(boundary.minimax(2, r, 8, "after"), 1.)
            self.assertAlmostEqual(boundary.minimax(2, r, 4*2**r, "unknown")**2, 1-1/r)

    def test_input_audit(self):
        from audit_inputs import run
        self.assertEqual(run(), saved("inputs.json"))

    def test_minimax_small_cube(self):
        # Exhaust every two-code map on four inputs, including constants.
        profiles = np.array(list(product((0, 1), repeat=2)))
        for code in product(range(2), repeat=4):
            collisions = [(i, j) for i, j in combinations(range(4), 2) if code[i] == code[j]]
            self.assertTrue(collisions)
            for i, j in collisions:
                support_gap = profiles[-1]-profiles[0]
                self.assertEqual(abs((profiles[i]-profiles[j])*support_gap).max(), 1)

    def test_observation_radius(self):
        a, b = [measured(21, k, .5) for k in LAWS]
        self.assertAlmostEqual(boundary.threshold(a, b), .3*np.sqrt(2))
        np.testing.assert_array_equal(measured(21, 2, 1.), measured(21, 3, 1.))
        with self.assertRaises(ValueError):
            boundary.demix([a, b], 1.)

    def test_noise_constant(self):
        rng = np.random.default_rng(551)
        s, t = rng.normal(size=(2, 4, 3))
        for c in (-1., 0., .45, .99):
            y = np.stack((s+t, s+c*t))
            direction = np.array([-np.sign(c), 1.])[:, None, None]*np.eye(3)[0]
            z = boundary.demix(y+.04*direction, c)
            self.assertAlmostEqual(np.linalg.norm(z-s, axis=-1).max(),
                                   boundary.uncertainty(c, .04))

    def test_twinning(self):
        for s, e in product(SEEDS, BOUNDS):
            p, q = [calibration((s, "repeat", e, i)) for i in LAWS]
            np.testing.assert_array_equal(p.history, q.history)
            np.testing.assert_array_equal(p.views, q.views)
            for layout in LAYOUTS:
                a, b = [clean_query(s, k, layout) for k in LAWS]
                self.assertGreater(metrics(a[None], b, 3)[0, 0], 1.)

    def test_separated_profiles(self):
        self.assertFalse(set(map(tuple, CAL)) & set(map(tuple, NOVEL)))
        self.assertEqual(len(set(map(tuple, np.concatenate((CAL, NOVEL))))), 16)
        for s in SEEDS:
            train, order = attributes(s)
            for side, x in enumerate(bits(sensors(s))):
                np.testing.assert_array_equal(x, train[side][:, order[side]])
                self.assertFalse(set(map(tuple, x)) & set(map(tuple, bits(sensors(s, True))[side])))
            self.assertEqual(np.linalg.matrix_rank(products(*train, PAIR)), 25)

    def test_no_query_call_during_calibration(self):
        with patch("worlds.clean_query", side_effect=AssertionError):
            p = calibration(JOBS[0])
            self.assertEqual(p.views.shape, (2, 3, 64, 8))


class WriterTests(TestCase):
    def test_packing_is_local(self):
        z = np.vstack((CAL, NOVEL))
        for drop in range(4):
            p = seal(z, drop)
            np.testing.assert_array_equal(np.bincount(p), np.full(8, 2))
            decoded = expand(p, drop, .5)
            visible = np.arange(4) != drop
            np.testing.assert_array_equal(decoded[:, visible], z[:, visible])
            for i in range(len(z)):
                self.assertEqual(p[i], seal(z[i], drop))
        with self.assertRaises(ValueError):
            expand(np.array([8], np.uint8), 0, 0.)

    def test_missing_values_have_no_route(self):
        x = bits(sensors(123))
        h = contexts(x).numpy()
        for k, (a, b) in enumerate(CHOICES):
            np.testing.assert_array_equal(h[k, :, a], 0.)
            np.testing.assert_array_equal(h[k, :, b+4], 0.)
            self.assertTrue(np.all((h[k] != 0).sum(1) == 6))

    def test_rectangles(self):
        rng = np.random.default_rng(344)
        y = rng.normal(size=(3, 64, 8))
        g = y.reshape(3, 8, 8, 8)
        d = double_change(y)
        for a, (i, j) in enumerate(combinations(range(8), 2)):
            for b, (k, l) in enumerate(combinations(range(8), 2)):
                np.testing.assert_allclose(d[:, a, b], g[:, i, k]-g[:, i, l]-g[:, j, k]+g[:, j, l],
                                           atol=1e-12)

    def test_witness_against_exhaustive_aliases(self):
        x = bits(sensors(45))
        y = np.random.default_rng(67).normal(size=(3, 64, 8))
        truth = np.linalg.norm(double_change(y), axis=-1)
        reference = []
        for a, b in CHOICES:
            mask = (DIFF @ seal(x[0], a) == 0)[:, None] | (DIFF @ seal(x[1], b) == 0)[None, :]
            reference.append(truth[:, mask].max())
        np.testing.assert_allclose(reference, witnesses(x, y))

    def test_low_error_unique_choice(self):
        for s, law in product(SEEDS, LAWS):
            p = calibration((s, "change", .02, law))
            c = boundary.demix(p.views, .5)
            ok = admissible(witnesses(bits(p.history), c), .06)
            self.assertEqual(ok.sum(), 1)
            _, perm = attributes(s)
            drop = CHOICES[np.flatnonzero(ok)[0]]
            self.assertTrue(all(perm[j, drop[j]] == 5-law for j in range(2)))

    def test_wide_uncertainty_is_not_a_certificate(self):
        cost = np.array([3., 1., 2.])
        np.testing.assert_array_equal(admissible(cost, 1.), [True]*3)
        np.testing.assert_array_equal(admissible(cost, None), [True]*3)
        np.testing.assert_array_equal(admissible(cost, .1), [False, True, False])
        self.assertEqual(choose(np.array([1., 1.-1e-11, 3.])), 0)

    def test_ema_and_gradients(self):
        m = Selector().double()
        h = contexts(bits(sensors(13)))
        x = torch.as_tensor(KNOTS)
        pred, state = m(h, x)
        self.assertEqual(pred.shape, (16, 3, 64, 8))
        z = torch.randn((3, 64, 8), dtype=torch.double)
        e = energy(pred, z, "ema")
        self.assertTrue(bool((e >= energy(pred, z, "edge")).all()))
        e.mean().backward()
        self.assertTrue(all(p.grad is None for p in m.teacher.parameters()))
        self.assertTrue(any(p.grad.norm() > 0 for p in m.encoder.parameters()))
        before = m.teacher[0].weight.clone()
        with torch.no_grad():
            m.encoder[0].weight.add_(1.)
        m.update()
        torch.testing.assert_close(m.teacher[0].weight, before+.02)

    def test_ridge_can_read_noiseless_selected_codes(self):
        s, law = 132, 2
        train, order = attributes(s)
        x = bits(sensors(s))
        z = products(*x, PAIR)
        weights = np.linalg.pinv(z) @ measured(s, law, 0.)
        choice = np.argmax(order == 5-law, axis=1)
        p = [seal(a, k) for a, k in zip(sensors(s, True), choice)]
        for layout in LAYOUTS:
            y = read(p, choice, x.mean(1), weights, edges(layout), QUERIES)
            np.testing.assert_allclose(y @ rotation(s).T, clean_query(s, law, layout), atol=1e-11)

    def test_metric_scales(self):
        y = clean_query(37, 2, "shared")
        z = metrics(np.stack((y, .4*y, .6*y)), y, 2)
        np.testing.assert_allclose(z[0], 0.)
        np.testing.assert_allclose(z[:, -1], [0., 1., 0.])
        self.assertAlmostEqual(z[1, 4], .6*1.1)

    def test_guard_does_not_read_future(self):
        with self.assertRaises(ValueError):
            evaluate({})


class CompatibilityTests(TestCase):
    def test_equilateral_counterexample(self):
        from compatibility import enclosing
        p = np.array([[0., 0.], [2., 0.], [1., np.sqrt(3.)]])
        c, r = enclosing(p)
        np.testing.assert_allclose(c, p.mean(0))
        self.assertAlmostEqual(r, 2/np.sqrt(3))
        self.assertLess(np.linalg.norm(p[:, None]-p[None], axis=-1).max()/2, 1.05)
        self.assertGreater(r, 1.05)

    def test_active_support(self):
        from compatibility import enclosing
        for n in range(1, 5):
            p = np.eye(n)
            c, r = enclosing(p)
            np.testing.assert_allclose(c, p.mean(0))
            self.assertAlmostEqual(r*r, 1-1/n)
        line = np.array([[0., 0.], [2., 0.], [1., 0.], [2., 0.]])
        for p in (line, line[::-1]):
            c, r = enclosing(p)
            np.testing.assert_allclose(c, [1., 0.])
            self.assertAlmostEqual(r, 1.)

    def test_invalid_support(self):
        from compatibility import enclosing
        for p in (np.empty((0, 8)), np.zeros((5, 2)), np.array([[np.inf]]), np.zeros(2)):
            with self.assertRaises(ValueError):
                enclosing(p)

    def test_every_point_in_demixed_ball_has_a_witness(self):
        rng = np.random.default_rng(8153)
        v = rng.normal(size=(2, 150, 8))
        eps = .16
        for c in (-1.5, -.5, 0., .5, .99, 2.5):
            y = boundary.demix(v, c)
            h = rng.normal(size=y.shape)
            h *= boundary.uncertainty(c, eps)/np.linalg.norm(h, axis=-1, keepdims=True)
            h *= np.linspace(0, 1, len(h))[:, None]
            f = y+h
            e_c = -(1-c)*h/(1+abs(c))
            e_1 = -np.sign(c)*e_c
            artifact = v[0]-f-e_1
            np.testing.assert_allclose(f+c*artifact+e_c, v[1], atol=1e-12)
            self.assertLessEqual(np.linalg.norm([e_c, e_1], axis=-1).max(), eps+1e-12)

    def test_no_declaration(self):
        from compatibility import decision
        x = bits(sensors(36201))
        noise = np.random.default_rng(311).normal(size=(3, 64, 8))
        for y, count in [(np.zeros_like(noise), 16), (noise, 0)]:
            check = decision(x, y, 0.)
            self.assertEqual(int(check["selected"]), -1)
            self.assertEqual(check["allowed"][-1].sum(), count)
        with self.assertRaises(ValueError):
            decision(x, noise[:, :-1], .1)

    def test_interaction_does_not_constrain_offsets(self):
        from compatibility import decision
        x = bits(sensors(36201))
        y = np.broadcast_to(np.eye(8)[PAIR[:, 0]], (3, 64, 8))
        check = decision(x, y, 0.)
        self.assertTrue(check["allowed"][0].all())
        self.assertFalse(check["allowed"][2].any())

    def test_manifest_and_result_linkage(self):
        from compatibility import FRESH, inputs
        old, fresh = saved("forecasts.json"), saved("fresh.json")
        self.assertEqual(old["files"], files())
        self.assertEqual(fresh["files"], inputs())
        self.assertEqual(set(map(name, JOBS)), set(old["records"]))
        self.assertEqual(set(map(name, FRESH)), set(fresh["records"]))
        ref = sha256((BASE/"forecasts.json").read_bytes()).hexdigest()
        self.assertEqual(saved("scores.json")["manifest"], ref)
        self.assertEqual(saved("audit.json")["previous"], ref)
        self.assertEqual(saved("audit.json")["fresh"],
                         sha256((BASE/"fresh.json").read_bytes()).hexdigest())

    def test_fresh_record_and_mutation(self):
        from compatibility import FRESH, panel
        job = FRESH[0]
        row = panel(job)
        committed = saved("fresh.json")["records"][name(job)]
        self.assertEqual(digest(row), committed)
        row["packets"][0, 0, 0] ^= 1
        self.assertNotEqual(digest(row), committed)

    def test_replay_neural_record(self):
        torch.set_num_threads(1)
        job = (SEEDS[0], "change", .16, LAWS[0])
        p = calibration(job)
        obs = dict(local=p.history, views=p.views, bound=np.array(p.bound),
                   setting=np.array(p.setting))
        fitted = fit(p, job[0])
        row = dict(obs, **fitted, **forecasts(job[0], fitted))
        self.assertEqual(digest(row), saved("forecasts.json")["records"][name(job)])

    def test_decisions_from_individual_records(self):
        from audit_choice import aggregate
        from compatibility import FRESH
        scores, audit = saved("scores.json"), saved("audit.json")
        self.assertFalse(scores["passed"])
        self.assertEqual(len(scores["records"]), 2*len(JOBS))
        for k in scores["primary"]:
            result = scores["summary"][k]
            self.assertEqual(result["retained"]["ema_guard"], [12, 12, 12])
            self.assertEqual(result["means"]["ema_guard"], result["means"]["ridge"])
            self.assertEqual(result["comparison"]["ridge"]["changed"], 0)
        for c, count in ((.5, 0), (-.5, 12)):
            rows = [audit["panels"][name(j)] for j in FRESH if j[1] == c]
            summary = aggregate(rows)
            self.assertEqual(summary, audit["results"][str(c)])
            self.assertEqual(summary["unique_correct"], [count, 12, 12])
            self.assertEqual(summary["unique_wrong"], [0, 0, 0])
        self.assertEqual(audit["same_packets"], 12)
        self.assertTrue(all(audit["no_increase"].values()))


class InteractionTests(TestCase):
    def test_exact_residual_space(self):
        from certificates import projector
        from interaction import residual_projector
        for a, b in CHOICES:
            left, right = seal(CAL, a), seal(CAL, b)
            h = projector(left, right)
            np.testing.assert_array_equal(h, 64*residual_projector(left, right))
            # The complementary space also equals the span of all double
            # changes for which at least one pair of codes collides.
            rows = np.kron(DIFF, DIFF)
            lost = ((DIFF@left == 0)[:, None] | (DIFF@right == 0)[None, :]).ravel()
            np.testing.assert_array_equal(rows[lost]@h, 64*rows[lost])
            self.assertEqual(np.linalg.matrix_rank(rows[lost]), np.trace(h)//64)

    def test_one_rectangle(self):
        from interaction import bounds, residual_projector
        # Both left objects encode identically. Best uniform repair costs 1/4.
        h = residual_projector([0, 0], [0, 1])
        y = np.array([[[0.], [0.], [0.], [1.]]])
        for r, verdict in [(.24, "infeasible"), (.26, "feasible"), (.25, "unresolved")]:
            result = bounds(y, h, r, 2)
            self.assertEqual(result["status"], verdict)
            self.assertAlmostEqual(result["lower"], .25)
            self.assertAlmostEqual(result["upper"], .25)

    def test_offset_invariance(self):
        from interaction import bounds, residual_projector
        rng = np.random.default_rng(8149)
        h = residual_projector(seal(CAL, 1), seal(CAL, 2))
        y = rng.normal(size=(3, 64, 8))
        offsets = rng.normal(size=(8, 8))[PAIR[:, 0]]+rng.normal(size=(8, 8))[PAIR[:, 1]]
        a, b = [bounds(z, h, .1) for z in (y, y+offsets)]
        for field in ("lower", "upper"):
            self.assertAlmostEqual(a[field], b[field])
        self.assertEqual(a["status"], b["status"])

    def test_rational_noise_budget(self):
        from certificates import integer_views
        from fractions import Fraction
        v = np.random.default_rng(77).normal(size=(2, 1, 5, 2))
        for c, eps in product((.5, -.5), BOUNDS):
            d, u, t = integer_views(v, c, eps)
            self.assertEqual(Fraction(t, d), Fraction(str(eps))*(1+abs(Fraction(c)))/(1-Fraction(c)))
            for a, b, value in zip(v[0].ravel(), v[1].ravel(), u.ravel()):
                expected = (Fraction(b)-Fraction(c)*Fraction(a))/(1-Fraction(c))
                self.assertEqual(Fraction(value, d), expected)
                self.assertIs(type(value), int)

    def test_strict_integer_boundary(self):
        from certificates import projector, primal, dual
        # A single checkerboard component with no main effects, all codes equal.
        z = np.zeros(8, np.uint8)
        h = projector(z, z)
        v = np.array([1., -1.]*4)
        w = np.outer(v, v).reshape(1, 64, 1)
        d = 2**64
        u = w.astype(int).astype(object)*d
        self.assertIsNone(primal(h, w, d, u, d))
        self.assertIsNone(dual(h, w[0], u[0], d))
        self.assertIsNotNone(primal(h, w, d, u, d+1))
        self.assertIsNotNone(dual(h, w[0], u[0], d-1))

    def test_three_capped_cases(self):
        from certificates import solve
        from compatibility import panel
        key = "fresh_0.16_0.5"
        first, second = [saved(f+".json")["panels"][key]
                         for f in ("interaction", "certificates")]
        capped = [j for j in first if first[j]["unresolved"]]
        self.assertEqual(len(capped), 3)
        for j in capped:
            seed, c, law = j.split("_")
            p = panel((int(seed), float(c), int(law)))
            replay = solve(bits(p["histories"]), p["views"], float(c), .16)
            self.assertEqual(replay, second[j]["entries"])
            self.assertTrue(all(r["status"] != "unresolved" for r in replay))

    def test_all_integer_decisions(self):
        first, second = [saved(f+".json") for f in ("interaction", "certificates")]
        for link in ("previous", "fresh"):
            self.assertEqual(first[link], saved("audit.json")[link])
            self.assertEqual(first[link], second[link])
        total, good = 0, 0
        for group, panels in second["panels"].items():
            for j, r in panels.items():
                a = first["panels"][group][j]
                self.assertTrue(set(a["strong"]) <= set(r["feasible"]) <= set(a["weak"]))
                self.assertIn(r["planted"], r["feasible"])
                for i, d in enumerate(r["entries"]):
                    total += 1
                    self.assertIn(d["status"], ("feasible", "infeasible"))
                    good += d["status"] == "feasible"
                    key = "squared_margin" if d["status"] == "feasible" else "separation_margin"
                    self.assertGreater(int(d[key]), 0)
                    self.assertIn(a["entries"][i]["status"], (d["status"], "unresolved"))
        self.assertEqual((total, good), (768, 101))
