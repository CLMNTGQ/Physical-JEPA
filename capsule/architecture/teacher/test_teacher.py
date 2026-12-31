"""Independent identities, counterexamples and replay checks for the finite test."""
from itertools import product
import json
import unittest

import numpy as np
import torch

from allocation import Writer, exact, metric, signature
from attribute import floor, pair_map
from controls import Codebook, open_indices, pack_indices
from fixture import HELD, SEEDS, WIDTHS, World, calibration, failure_controls
from new_seal import PANELS, frozen_files, inputs
from new_score import summarize
from score import DOUBLE, evaluate, measures, summarise
from seal import JOBS, NAMES, ROOT, digest, evidence, freeze, key
from target import diagnostics, fit_readout, projector, repair
from train import Batch, PRIMARY, extra, forward_train, model_for, outputs, train


class TeacherTests(unittest.TestCase):
    def setUp(self):
        self.p = evidence(SEEDS[0], "shared")
        self.batch = Batch(self.p)
        self.model = model_for(SEEDS[0], 5)

    def test_graph(self):
        for layout in HELD:
            w = World(SEEDS[0])
            p = calibration(w, layout)
            self.assertEqual(len(w.requests), 1)
            self.assertEqual(len(p.observed), 112)
            self.assertEqual(len(p.query), 32)
            self.assertFalse(set(map(tuple, p.observed)) & set(map(tuple, p.query)))
            for side in range(2):
                self.assertEqual(len(np.unique(p.observed[:, side])), 12)
            q = projector(torch.as_tensor(p.observed))
            torch.testing.assert_close(q, q.T)
            torch.testing.assert_close(q @ q, q)
            self.assertAlmostEqual(q.trace().item(), 100.)
            self.assertTrue(torch.allclose(q.sum(1), torch.zeros(112, dtype=q.dtype)))

    def test_full_rank_does_not_imply_preservation(self):
        c = failure_controls()
        self.assertEqual(c["covariance_rank"], 8)
        self.assertEqual(c["teacher_norm"], 0.)
        self.assertEqual(c["measured_change"], 4.)
        self.assertEqual(c["nonlinear_spurious"], 8.)
        self.assertTrue(c["same_histories"])
        p = self.p
        p.bodies[1] = p.bodies[0]
        with self.assertRaises(ValueError):
            Batch(p)

    def test_gram_and_best_projection(self):
        y, p = self.batch.y, self.batch.p
        z = self.model.encoder(y)
        t, q = repair(y, z, p)
        self.assertFalse(t.requires_grad)
        x, h = (p @ y).flatten(0, 1), (p @ t).flatten(0, 1)
        torch.testing.assert_close(x @ x.T, h @ h.T)
        torch.testing.assert_close(t-p @ t, z-p @ z)
        torch.testing.assert_close(fit_readout(y, t, p), q.T)
        expected = diagnostics(y, z.detach(), p)
        self.assertAlmostEqual(float((t-z.detach()).square().sum()/x.square().sum()),
                               expected["shared_cost"])
        self.assertGreaterEqual(expected["excess"], -1e-12)
        for _ in range(10):
            rot = torch.linalg.qr(torch.randn_like(q))[0]
            self.assertLessEqual((t-z).norm().item(), (x @ rot-(p @ z).flatten(0, 1)).norm().item()+1e-9)

    def test_command_flip(self):
        y = torch.tensor([[[1.], [-1.]], [[1.], [-1.]]], dtype=torch.double)
        z = y.clone()
        z[1].neg_()
        p = torch.eye(2, dtype=y.dtype)-.5
        a = diagnostics(y, z, p)
        self.assertAlmostEqual(a["shared_cost"], 2.)
        self.assertAlmostEqual(a["excess"], 2.)
        torch.testing.assert_close(fit_readout(y, z, p), torch.zeros((1, 1), dtype=y.dtype))

    def test_unobserved_and_rank_deficient_directions(self):
        y, p = self.batch.y.clone(), self.batch.p
        y[..., 4:] = 0.
        z = torch.randn_like(y)
        t, _ = repair(y, z, p)
        torch.testing.assert_close((p @ t) @ fit_readout(y, t, p), p @ y, atol=1e-10, rtol=0.)
        with self.assertRaises(ValueError):
            repair(y, z[..., :-1], p)
        with self.assertRaises(ValueError):
            diagnostics(y*0, z, p)

    def test_batched_predictions(self):
        b, m = self.batch, self.model
        pred = forward_train(m, b)[0]
        data, _, _ = outputs(m, b, 5, PRIMARY)
        self.assertEqual(data["body"].dtype, np.uint8)
        self.assertEqual(data["support"].shape, (12, 1))
        self.assertEqual(pred.shape, b.y.shape)
        i, j = b.edges.T
        single = m.predict(m.seal("body", b.body)[i], m.seal("support", b.support)[j],
                           torch.ones(len(i), 1, dtype=torch.double))
        torch.testing.assert_close(single, pred[2])

    def test_separation_ignores_held_entries(self):
        b = self.batch
        _, _, x, y = forward_train(self.model, b)
        a = extra(b, b.y, x, y, 147, "selected")
        fake = b.y.clone().view(21, 16, -1)
        fake[1:] = 1e6
        torch.testing.assert_close(a, extra(b, fake.view_as(b.y), x, y, 147, "selected"))
        a.backward()
        self.assertTrue(all(p.grad is None for p in self.model.teacher.parameters()))

    def test_single_deterministic_replay(self):
        net, _ = train(self.batch, SEEDS[0], 5, PRIMARY)
        data, _, _ = outputs(net, self.batch, 5, PRIMARY)
        seal = json.loads((ROOT/"sealed.json").read_text())
        name = key((SEEDS[0], "shared", 5))
        self.assertEqual(digest(data), seal["jobs"][name]["arms"][PRIMARY]["digest"])

    def test_baselines(self):
        x = self.p.bodies
        for n in WIDTHS:
            v = np.array([0, (1 << n)-1])
            np.testing.assert_array_equal(open_indices(pack_indices(v, n)), v)
            for name in ("squared", "group", "sign"):
                f = Codebook(x, name, n)
                codes = f.seal(x)
                for k, row in enumerate(x):
                    np.testing.assert_array_equal(f.seal(row[None])[0], codes[k])
                if name != "sign" and n >= 5:
                    np.testing.assert_allclose(f.decode(codes), x[:, 0, :4])

    def test_public_scoring(self):
        p = self.p
        truth = np.arange(2*32*8.).reshape(2, 32, 8)
        truth[0, 0, 0] += 3.
        out = measures(truth*0., truth)
        np.testing.assert_allclose(out["block"], [3., 0.])
        self.assertEqual(out["unresolved"], 144)
        with self.assertRaises(ValueError):
            evaluate({})
        self.assertEqual(len(pair_map(p.query, np.zeros(12), np.zeros(12))[0]), 1)


class AttributionTests(unittest.TestCase):
    def test_floor_full_and_colliding(self):
        rng = np.random.default_rng(907)
        truth = rng.normal(size=(2, 16, 5))
        z = np.zeros_like(truth)
        exact = floor(truth, truth, np.eye(16), DOUBLE)
        self.assertLess(exact["writer"], 1e-15)
        erased = floor(truth, z, np.ones((16, 1)), DOUBLE)
        self.assertAlmostEqual(erased["writer"], erased["total"])
        self.assertAlmostEqual(erased["lower"], erased["upper"])
        with self.assertRaises(ValueError):
            floor(truth, truth, np.ones((16, 1)), DOUBLE)

    def test_context_alias_matches_half_disagreement(self):
        rng = np.random.default_rng(732)
        y = rng.normal(size=(2, 32, 3))
        pred = np.tile((y[:, :16]+y[:, 16:])/2, (1, 2, 1))
        cells = np.tile(np.eye(16), (2, 1))
        r = floor(y, pred, cells, np.kron(np.eye(2), DOUBLE))
        expected = np.linalg.norm(DOUBLE @ (y[:, :16]-y[:, 16:]), axis=-1).max()/2
        self.assertAlmostEqual(r["upper"], expected)
        self.assertAlmostEqual(r["remainder"], 0.)
        self.assertLessEqual(r["lower"], expected+1e-10)

    def test_random_packet_assignments(self):
        rng = np.random.default_rng(740)
        for _ in range(25):
            table = np.eye(7)[rng.integers(7, size=32)]
            y = rng.normal(size=(2, 32, 3))
            pred = table @ rng.normal(size=(2, 7, 3))
            r = floor(y, pred, table, np.kron(np.eye(2), DOUBLE))
            self.assertAlmostEqual(r["writer"]+r["remainder"], r["total"])
            self.assertLessEqual(r["lower"], r["upper"]+1e-10)


class AllocationTests(unittest.TestCase):
    def test_partition_solver_by_enumeration(self):
        rng = np.random.default_rng(231)
        x = rng.normal(size=(7, 4))
        v = rng.normal(size=(4, 3))
        w = x @ v
        loss = np.inf
        for ids in product(range(3), repeat=len(x)):
            if len(set(ids)) != 3:
                continue
            cost = 0.
            for j in range(3):
                group = w[np.array(ids) == j]
                cost += ((group-group.mean(0))**2).sum()
            loss = min(loss, cost)
        _, optimum = exact(x, v @ v.T, 3)
        self.assertAlmostEqual(loss, optimum)
        with self.assertRaises(ValueError):
            exact(x, -np.eye(4), 3)

    def test_sensor_locality_and_invariance(self):
        for layout in HELD:
            p = evidence(34101, layout)
            b = Batch(p)
            t, _ = repair(b.y, torch.randn_like(b.y), b.p)
            for role, h, novel in zip(("body", "support"), (p.bodies, p.supports), inputs(43101)):
                x = h[:, 0, :4]
                g, r = [metric(x, signature(p.observed, a, role)) for a in (p.y, t.numpy())]
                np.testing.assert_allclose(g, r, atol=1e-10)
                w, v = Writer(x, g), Writer(x, r)
                np.testing.assert_array_equal(w.seal(novel), v.seal(novel))
                for i in range(len(novel)):
                    np.testing.assert_array_equal(w.seal(novel[i:i+1])[0], w.seal(novel)[i])
                self.assertEqual(len(np.unique(w.seal(x))), 8)

    def test_archives_and_decisions(self):
        def read(name):
            return json.loads((ROOT/(name+".json")).read_text())
        data, latest = read("results"), read("allocation")
        sealed = read("sealed")
        self.assertEqual(sealed["files"], freeze())
        self.assertEqual(len(sealed["jobs"]), len(JOBS))
        self.assertEqual(len(NAMES), 20)
        self.assertEqual(read("new_seal")["files"], frozen_files())
        self.assertEqual(len(latest["records"]), len(PANELS))
        for layout in HELD:
            for width in WIDTHS:
                agg = summarise(data["records"], sealed["jobs"], layout, width)
                self.assertEqual(agg, data["summary"][str(width)][layout])
                self.assertFalse(agg["decisions"]["forecast"]["passed"])
            for p in ("known", "new"):
                row = summarize(latest["records"], p, layout)
                self.assertEqual(row, latest["summary"][p][layout])
                self.assertEqual(row["table"]["projected"], row["table"]["direct"])
                self.assertFalse(row["raw"]["passed"])


class RadiusTests(unittest.TestCase):
    def test_radius_attained(self):
        from radius import first_tie
        d = np.diag([3., -2., 0.])[None]
        r, e = first_tie(d)
        self.assertAlmostEqual(r, .2)
        self.assertAlmostEqual(np.linalg.norm(e, 2), 1.)
        self.assertAlmostEqual(np.trace((np.eye(3)+r*e) @ d[0]), 0.)
        self.assertGreater(np.trace((np.eye(3)+.19*e) @ d[0]), 0.)
        self.assertLess(np.trace((np.eye(3)+.21*e) @ d[0]), 0.)
        self.assertEqual(first_tie(np.zeros_like(d))[0], 0.)

    def test_radius_by_perturbation(self):
        from radius import certificate
        rng = np.random.default_rng(954)
        x, novel = rng.normal(size=(2, 9, 4))
        g = np.diag([2., 3., 1., 5.])
        centers = Writer(x, g).centers
        r = certificate(x, g, centers, novel)["either"]
        self.assertGreater(r, 0)
        ref = Writer(x, g).seal(novel)
        for _ in range(10):
            a = rng.normal(size=(4, 4))
            e = a+a.T
            h = np.sqrt(g) @ (np.eye(4)+.99*r*e/np.linalg.norm(e, 2)) @ np.sqrt(g)
            w = Writer(x, h)
            np.testing.assert_allclose(w.centers, centers)
            np.testing.assert_array_equal(w.seal(novel), ref)

    def test_radius_archive(self):
        from radius import run
        a = run()
        self.assertEqual(a, json.loads((ROOT/"radius.json").read_text()))
        self.assertTrue(all(r["partitions"] == 159027 and r["either"] > 0 for r in a["rows"]))


class RepeatTests(unittest.TestCase):
    def test_estimators(self):
        from repeats import repeat_metrics
        rng = np.random.default_rng(6258)
        a, b = rng.normal(size=(2, 4, 9))
        mean, raw, psd = repeat_metrics(a, b)
        np.testing.assert_allclose(mean-raw, (a-b) @ (a-b).T/4)
        self.assertGreaterEqual(np.linalg.eigvalsh(psd).min(), -1e-12)
        q, _ = np.linalg.qr(rng.normal(size=(9, 9)))
        np.testing.assert_allclose(repeat_metrics(a @ q, b @ q), (mean, raw, psd),
                                   atol=1e-12)
        with self.assertRaises(ValueError):
            repeat_metrics(a, b[:, :-1])

    def test_unbiased_before_projection(self):
        from repeats import repeat_metrics
        rng = np.random.default_rng(728)
        a, u, v = rng.normal(size=(3, 5, 6))
        matrices = [repeat_metrics(a+e*u, a+f*v)[1]
                    for e, f in product((-1, 1), repeat=2)]
        np.testing.assert_allclose(np.mean(matrices, axis=0), a @ a.T, atol=1e-13)
        shared = (matrices[0]+matrices[-1])/2
        np.testing.assert_allclose(shared, a @ a.T+(u @ v.T+v @ u.T)/2, atol=1e-13)

    def test_exact_cube_and_clipping_cost(self):
        from repeats import run
        example = run()
        self.assertEqual(example, json.loads((ROOT/"repeats.json").read_text()))
        self.assertEqual(example["partitions"], 127)
        self.assertEqual(example["mean_errors"], dict(mean=4, cross_psd=2, per_axis=2))
        np.testing.assert_array_equal(example["raw_expected"], np.diag([1, 0, 0]))
        np.testing.assert_array_equal(example["clipped_expected"], np.diag([1, 5, 5]))
        np.testing.assert_array_equal(example["shared_raw_expected"], np.diag([1, 10, 10]))
        for row in example["rows"]:
            e, f = row["signs"]
            self.assertAlmostEqual(row["scalar_floor"], 3.5 if e == f else 1.5)
            self.assertEqual(row["mean"]["axes"], ["b", "c"])
            self.assertEqual(row["cross_psd"], row["per_axis"])
            self.assertEqual(row["cross_psd"]["axes"], ["b", "c"] if e == f else ["a"])
