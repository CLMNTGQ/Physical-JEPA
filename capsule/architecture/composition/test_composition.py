"""Independent finite checks of evidence, predictions, deployment and targets."""
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
import tempfile
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

import capacity
from capsule import ComposedCapsule, ProductOpening, interaction_loss, pack, target
from lock import ROOT, calibrate, files, freeze, run
from score import metrics, report, truth, verify
from target_audit import scalar_check
from worlds import Apparatus, JOBS, QUERIES, name
from writer import (ALL, BASIS, CODES, FEATURES, GROUP, PILOT, FIXED, TRIPLES, center,
                    design, extend, learn, read, seal, unpack)


def result(stem):
    return json.loads((ROOT/(stem+".json")).read_text())


class Mathematics(TestCase):
    def test_integer_certificate(self):
        self.assertEqual(capacity.run(), result("capacity"))
        self.assertEqual(len(TRIPLES), 455)
        self.assertEqual(len(BASIS), 420)
        self.assertEqual(len(np.unique(GROUP)), 15)

    def test_all_partitions(self):
        for i, g in enumerate(GROUP):
            k = seal(ALL, i)
            np.testing.assert_array_equal(k, k[ALL ^ g])
            np.testing.assert_array_equal(np.bincount(k), np.full(8, 2))

    def test_pilot_minimal_for_pair_only_identification(self):
        # Five rows have at most ten distinct pair differences.
        self.assertLess(5*4//2, 14)
        for h in range(1, 16):
            p = extend(h)
            for i in np.flatnonzero(GROUP == h):
                self.assertEqual(len(np.unique(CODES[i, PILOT])), 5)
                self.assertEqual(len(np.unique(CODES[i, p])), 7)

    def test_plane_in_every_seven_point_complement(self):
        for held in combinations(range(16), 7):
            self.assertLess(len({a ^ b for a, b in combinations(held, 2)}), 21)
        self.assertEqual(len({a ^ b for a, b in combinations(PILOT, 2)}), 15)

    def test_ten_observations(self):
        # Reconstruct each of the 420 rank-three centered spans independently.
        y = FEATURES[FIXED, 1:].astype(float)
        y -= y.mean(0)
        for triple in BASIS:
            f = y[:, triple-1]
            residual = y-f@np.linalg.lstsq(f, y, rcond=None)[0]
            identified = np.flatnonzero(np.linalg.norm(residual, axis=0) < 1e-10)+1
            np.testing.assert_array_equal(identified, triple)

    def test_rank_three_modes_on_both_roles(self):
        rng = np.random.default_rng(552)
        for i in range(len(BASIS)):
            j = (17*i+9) % len(BASIS)
            x, u = [FEATURES[PILOT][:, BASIS[k]] for k in (i, j)]
            y = np.einsum("ia,qabc,jb->qijc", x, rng.normal(size=(3, 3, 3, 2)), u)
            plan = design(y, 0)
            np.testing.assert_array_equal(plan["group"], GROUP[[i, j]])

    def test_nonidentification_witness(self):
        a = capacity.ambiguity()
        self.assertTrue(a["same_calibration"])
        self.assertEqual(abs(a["difference"][2]), 2)
        for h in ("first", "second"):
            self.assertIn(tuple(a[h]), set(map(tuple, BASIS)))
        self.assertTrue(set(a["rectangle"]).isdisjoint(a["profiles"]))

    def test_additive_offsets_invariant(self):
        x = np.random.default_rng(4501).normal(size=(3, 8, 8, 3))
        np.testing.assert_allclose(center(x), center(x+2*x[:, :1]+4*x[:, :, :1]), atol=1e-12)

    def test_degenerate_candidate_set(self):
        p = design(np.zeros((3, 6, 6, 1)), 0.)
        c = learn(p, np.zeros((3, 8, 8, 1)), 0.)
        self.assertTrue(c["eligible"].all())
        self.assertFalse(c["certified"])

    def test_unrestricted_table_needs_fifteen(self):
        for i, j in combinations(ALL, 2):
            k = np.flatnonzero(GROUP == (i ^ j))[0]
            self.assertEqual(len(np.unique(CODES[k, np.setdiff1d(ALL, [i, j])])), 7)
        for i in ALL:
            self.assertTrue(all(len(set(row)) == 8 for row in np.delete(CODES, i, axis=1)))


class Observations(TestCase):
    def test_seal_one_local_input(self):
        for j in (0, 187, 419):
            a = seal(ALL, j)
            self.assertEqual(a.dtype, np.uint8)
            for i in ALL:
                self.assertEqual(seal(i, j), a[i])

    def test_reject_invalid(self):
        for v in [-1, 16, 5.2]:
            with self.assertRaises(ValueError):
                seal(v, 0)
        with self.assertRaises(ValueError):
            unpack(np.array([8], dtype=np.uint8))
        with self.assertRaises(ValueError):
            read(np.array([1], np.uint8), np.array([3], np.uint8), [1.01], np.zeros((3, 3, 3, 1)))

    def test_adaptive_observation_ledger(self):
        for job in JOBS:
            p = Apparatus(job)
            state = calibrate(p.grid, job[1])
            self.assertEqual(len(p.edges()), 64)
            for role in range(2):
                self.assertEqual(set(p.edges()[:, role]), set(state["train"][role]))
                self.assertEqual(len(set(ALL)-set(state["train"][role])), 8)
            self.assertTrue(state["certified"])

    def test_reject_changed_pilot(self):
        a = Apparatus(JOBS[0])
        def corrupt(x, u):
            y = a.grid(x, u)
            if len(x) == 8:
                y[0, 0, 0, 0] += 1.
            return y
        with self.assertRaises(ValueError):
            calibrate(corrupt, 0.)

    def test_no_test_oracle_during_fit(self):
        a = Apparatus(JOBS[10])
        with patch("score.truth", side_effect=AssertionError), patch("lock.law", side_effect=AssertionError):
            calibrated = calibrate(a.grid, JOBS[10][1])
        self.assertTrue(calibrated["certified"])

    def test_interaction_metric_by_enumeration(self):
        rng = np.random.default_rng(311)
        y = truth(37100, np.stack((ALL[:8], ALL[8:])))
        e = rng.normal(size=y.shape)
        errors = [np.linalg.norm(r[i, j]-r[i, l]-r[k, j]+r[k, l])
                  for r in e for i, k in combinations(range(8), 2)
                  for j, l in combinations(range(8), 2)]
        m = metrics(y+e, y, "complete")
        self.assertAlmostEqual(m["maximum"], max(errors))
        self.assertEqual(metrics(y, y, "complete")["lost"], 0)

    def test_missing_weak_signal(self):
        z = np.zeros((2, 8, 8, 8))
        for mode in ("complete", "separate", "shared"):
            m = metrics(z, z, mode)
            self.assertIsNone(m["weak_max"])
            self.assertEqual(m["nonzero"], 0)

    def test_manifest(self):
        self.assertEqual(files(), result("forecasts")["files"])
        self.assertEqual(result("scores")["manifest"],
                         sha256((ROOT/"forecasts.json").read_bytes()).hexdigest())

    def test_archive_replay_and_corruption(self):
        with tempfile.TemporaryDirectory() as d:
            cache = Path(d)/"study"
            run(cache)
            self.assertEqual(report(cache), result("scores"))
            path = cache/(name(JOBS[-1])+".npz")
            with np.load(path, allow_pickle=False) as f:
                a = dict(f)
            a["packet_primary"][0, 0] ^= 1
            np.savez(path, **a)
            with self.assertRaises(ValueError):
                verify(cache)

    def test_bounds_and_attribution(self):
        for r in result("scores")["panels"].values():
            self.assertTrue(r["checked"])
            self.assertFalse(r["violation"])
            self.assertEqual(r["missing_table_pairs"], 28)
            self.assertEqual(r["scores"]["free"], r["scores"]["primary"])
            self.assertTrue(r["choices"]["canonical"]["grouping"])
            self.assertFalse(r["choices"]["deletion"]["grouping"])


class Deployment(TestCase):
    def test_pytorch_replays_every_deployed_packet(self):
        for job in JOBS:
            a = freeze(job)
            module = ComposedCapsule(a["primary"], a["reader_primary"])
            packets = []
            for side, role in enumerate(("body", "support")):
                bits = torch.from_numpy(FEATURES[a["held"][side]][:, [8, 4, 2, 1]])
                p = module.seal(role, bits)
                np.testing.assert_array_equal(p.numpy().ravel(), a["packet_primary"][side])
                packets.append(p)
            for i, q in enumerate(QUERIES):
                pred = module.predict(packets[0].repeat_interleave(8, 0), packets[1].repeat(8, 1),
                                      torch.full((64, 1), float(q)))
                np.testing.assert_allclose(pred.reshape(8, 8, 8).numpy(), a["forecast_primary"][i],
                                           atol=1e-12)

    def test_restore_compiled_masks(self):
        x = torch.from_numpy(FEATURES[:, [8, 4, 2, 1]])
        k = np.zeros((3, 3, 3, 8))
        a, b = [ComposedCapsule(z, k) for z in ([1, 2], [33, 99])]
        self.assertEqual(set(a.state_dict()), {"indices", "kernel"})
        b.load_state_dict(a.state_dict())
        for role in ("body", "support"):
            torch.testing.assert_close(a.seal(role, x), b.seal(role, x))
        with self.assertRaises(ValueError):
            a.seal("body", x+1)
        with self.assertRaises(ValueError):
            a.predict(a.seal("body", x), a.seal("support", x), torch.ones(16, 1)*2)

    def test_closed_form_target(self):
        s = scalar_check()
        self.assertEqual(s["post"]["classes"], [16, 16])
        self.assertEqual([s[k]["width"][0] for k in ("post", "pre", "tangent")], [10, 6, 3])
        self.assertEqual(s["worst"]["common_partition_lower"], 3)
        self.assertEqual(s["worst"]["construction_upper"], 3)

    def test_only_context_receives_gradients(self):
        teacher = torch.nn.Sequential(torch.nn.Linear(4, 7), torch.nn.GELU()).double().eval()
        raw = torch.randn(4, 5, 4, dtype=torch.double, requires_grad=True)
        for mode in ("post", "pre", "tangent"):
            p = torch.randn(4, 5, 7, dtype=torch.double, requires_grad=True)
            interaction_loss(p, teacher, raw, raw[0, 0], mode).backward()
            self.assertGreater(float(p.grad.norm()), 0)
            self.assertIsNone(raw.grad)
            self.assertTrue(all(a.grad is None for a in teacher.parameters()))

    def test_jacobian_matches_symmetric_difference(self):
        m = torch.nn.Sequential(torch.nn.Linear(3, 8), torch.nn.Tanh()).double().eval()
        g = torch.Generator().manual_seed(713)
        b = torch.randn(3, generator=g, dtype=torch.double)
        y = torch.randn(6, 6, 3, generator=g, dtype=torch.double)
        h = 1e-5
        plus, minus = [target(m, b+sign*h*y, b, "pre") for sign in (1, -1)]
        torch.testing.assert_close((plus-minus)/(2*h), target(m, y, b, "tangent"),
                                   atol=1e-9, rtol=1e-8)

    def test_independent_offsets(self):
        teacher = torch.nn.SiLU().double().eval()
        x = torch.randn(6, 6, 3, dtype=torch.double)
        z = x+x[:1]+x[:, :1]
        for mode in ("pre", "tangent"):
            torch.testing.assert_close(target(teacher, x, x[0, 0], mode),
                                       target(teacher, z, x[0, 0], mode))
        with self.assertRaises(ValueError):
            target(teacher.train(), x, x[0, 0], "pre")

    def test_nonlinear_compilation(self):
        torch.manual_seed(337)
        model = torch.nn.Sequential(torch.nn.Linear(5, 13), torch.nn.Tanh()).double().eval()
        b, d = torch.randn(5, dtype=torch.double), torch.randn(3, 5, dtype=torch.double)
        signs = torch.tensor(list(product((-1., 1.), repeat=3)),
                             dtype=torch.double)
        packets = pack(signs)
        compiled = ProductOpening.compile(model, b, d)
        y = b+(signs[:, None]*signs[None])@d
        pred = compiled(packets.repeat_interleave(8, 0), packets.repeat(8, 1))
        torch.testing.assert_close(pred.reshape(8, 8, -1), target(model, y, b, "pre"))
        self.assertEqual(float(compiled.residual_curve()[-1]), 0.)
        with self.assertRaises(ValueError):
            ProductOpening.compile(model, b, d, 8)

    def test_audit_record_integrity(self):
        a, c, e = [result(k)["records"] for k in ("targets", "cost", "expansion")]
        self.assertEqual(set(a), set(c))
        self.assertEqual(set(a), set(e))
        self.assertEqual(len(a), 160)
        for key in a:
            self.assertAlmostEqual(a[key]["tangent"]["change"], c[key]["tangent"])
            self.assertAlmostEqual(e[key]["curve"][2], c[key]["width3_lower"])
            self.assertLess(e[key]["max_gap"], 1e-10)
            self.assertLess(e[key]["reconstruction"], 1e-10)
