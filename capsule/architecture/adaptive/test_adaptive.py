"""Tests for the finite-grid writer. No simulator or sensor training required."""
import json
from itertools import product
import unittest

import numpy as np
import torch

from evaluate import (ACTIONS, HERE, RADII, SIGNS, calibration, grid, load, metrics,
                      predictions, read_packet)
from conditional import ConditionalCapsule, SelectBit
from model import hard_bits, pack
from optimality import run, verify
from rig import collision
from stress import (CANDIDATES, blocked_fit, ids, rectangles, restricted,
                    training_blocks)
from writers import (average, center_supports, certify, choices, completions,
                     costs, independent, optimize, partner, write)


def pairings(items):
    if not items:
        yield []
    else:
        for i in range(1, len(items)):
            for rest in pairings(items[1:i]+items[i+1:]):
                yield [(items[0], items[i])] + rest


def mate(pairs):
    a = np.empty(2*len(pairs), dtype=int)
    for i, j in pairs:
        a[i], a[j] = j, i
    return a


class Interface(unittest.TestCase):
    def test_packets(self):
        for mask in [0, 255, 767, 9215, 65535, 38904]:
            encoded = [write(h, mask) for h in SIGNS]
            self.assertEqual(len(set(encoded)), 32)
            p = partner(mask)
            for i, packet in enumerate(encoded):
                self.assertEqual(len(packet), 1)
                self.assertEqual(packet, encoded[p[i]])
                self.assertEqual(set(completions(packet, mask)), {i, p[i]})
            torch_bytes = pack(hard_bits(SelectBit(mask)(torch.tensor(SIGNS))))
            self.assertEqual(b"".join(encoded), torch_bytes.numpy().tobytes())
        with self.assertRaises(ValueError):
            completions(bytes([32]), 1)
        with self.assertRaises(ValueError):
            write(SIGNS[0], 65536)

    def test_sixteen_bit_path(self):
        torch.manual_seed(0)
        model = ConditionalCapsule.quadratic(masks={"body": 65535, "support": 767})
        x = torch.randn(8, 2, 25)
        b, s = [model.seal(role, x) for role in ("body", "support")]
        self.assertEqual(b.shape, (8, 2))
        self.assertEqual(sum(m.packed.numel() for m in model.modules()
                             if isinstance(m, SelectBit)), 4)
        torch.testing.assert_close(b[1:2], model.seal("body", x[1:2]))
        q = torch.full((8, 1), .42)
        y = model.opening(model._write("body", x)[0], model._write("support", x)[0], q)
        torch.testing.assert_close(y, model.predict(b, s, q))
        y.square().sum().backward()
        self.assertIsNotNone(model.heads["support"][0].weight.grad)

    def test_routing(self):
        raw = torch.zeros(1, 17, requires_grad=True)
        layer = SelectBit(1 << 15)
        layer(raw).sum().backward()
        self.assertEqual(raw.grad[0, 4], 0.)
        self.assertEqual(raw.grad[0, 5], 1.)
        self.assertEqual(raw.grad.sum(), 16.)


class Mathematics(unittest.TestCase):
    def test_cost_decomposition_and_solver(self):
        rng = np.random.default_rng(42)
        for n in (1, 2, 4, 5):
            f = rng.normal(size=(4*n, 4*n, 3))
            cost, a, b = costs(f)
            (left, right), best = optimize(cost)
            sep = independent(a, b)
            certificate = certify(cost, sep)
            i = np.arange(4*n)
            totals = {}
            for x, y in product(range(2**n), repeat=2):
                u = i ^ (1 << ((x >> (i//4)) & 1))
                v = i ^ (1 << ((y >> (i//4)) & 1))
                totals[x, y] = (center_supports(f - average(f, u, v))**2).sum()
            self.assertAlmostEqual(totals[left, right], min(totals.values()))
            self.assertAlmostEqual(best, min(totals.values()))
            self.assertLessEqual(totals[sep]-best, certificate["regret_bound"]+1e-8)

    def test_restricted(self):
        blocks = np.random.default_rng(17).normal(size=(16, 16, 2, 2))
        i, j = np.indices((16, 16))
        def energy(pair):
            x, y = pair
            return blocks[i, j, choices(16)[x].astype(int)[:, None],
                          choices(16)[y].astype(int)].sum()
        self.assertEqual(restricted(blocks, CANDIDATES),
                         min(product(CANDIDATES, repeat=2), key=energy))

    def test_global_certificate_tiny(self):
        # Four choices of object with highly distinct pairs. Check every
        # alternative balanced partition of the two axes.
        t = np.array([0., .2, 4., 4.1])
        f = ((t[:, None]+2)*t[None, :])[..., None]
        p = np.array([1, 0, 3, 2])
        cert = verify(f, p, p)
        all_pairs = [mate(v) for v in pairings(list(range(4)))]
        objectives = [(center_supports(f - average(f, b, s))**2).sum()
                      for b, s in product(all_pairs, repeat=2)]
        self.assertAlmostEqual(min(objectives), cert["minimum_sse"])
        self.assertEqual(objectives.count(min(objectives)), 1)
        with self.assertRaises(ValueError):
            verify(f, p, p, [10**10, 10**10])
        with self.assertRaises(ValueError):
            verify(f, p, np.array([2, 3, 0, 1]), [0, 0])

    def test_gain_ambiguity(self):
        x, y = [1., 2.], [2., 4.]
        self.assertEqual(collision(x, y, (1., 2.))["minimum_noise"], 0.)
        ans = collision(x, y, (1., 2.), [1.])
        self.assertAlmostEqual(ans["minimum_noise"], 1/3)
        for v, g in zip((x, y), ans["gains"]):
            self.assertAlmostEqual(np.max(abs(np.r_[v, 1]*g - ans["common_record"])), 1/3)

    def test_difference_metric(self):
        f = np.random.default_rng(55).normal(size=(4, 4, 25))
        v = metrics(f, 0)
        x = f[..., 9]
        d = x[:, :, None] - x[:, None, :]
        self.assertAlmostEqual(v["signed"]**2, (d**2).mean())
        self.assertAlmostEqual(v["double_change"]**2, ((d[:, None]-d[None])**2).mean())


class Evidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.params = load()
        cls.tables, cls.inputs = grid(cls.params)
        cls.archive = json.loads((HERE / "results.json").read_text())

    def test_packet_only_demo(self):
        for (r, k), row in zip(self.tables, self.archive["rows"], strict=True):
            masks = row["calibration"]["masks"]["independent"]
            for i, j in ((9, 2), (24, 45), (8, 57)):
                packet = write(SIGNS[i], masks[0]), write(SIGNS[j], masks[1])
                y = read_packet(self.params, r, k, masks, *packet)
                z = average(self.tables[r, k]["trajectory"], *map(partner, masks))[i, j]
                np.testing.assert_allclose(y, z, atol=4e-5, rtol=2e-6)

    def test_switch_selection_excludes_held_cell(self):
        held = (1., 1)
        altered = {key: (None if r == held[0] or k == held[1] else val)
                   for key, val in self.tables.items() for r, k in [key]}
        x = calibration(altered, held)
        for name, table in calibration(self.tables, held).items():
            np.testing.assert_array_equal(x[name], table)

    def test_checkerboard_off_pair(self):
        for orientation in (0, 1):
            t = {key: {task: x.copy() for task, x in tables.items()}
                 for key, tables in self.tables.items()}
            base = blocked_fit(training_blocks(t, 1., 1, orientation))
            for (_, k), tables in t.items():
                for x in tables.values():
                    for a, b in rectangles(1-orientation):
                        x[np.ix_(ids(a), ids(b))] = np.nan
                        for masks in base.values():
                            for h, obj in zip(masks, (a, b)):
                                np.testing.assert_array_equal(np.sort(partner(h)[ids(obj)]), ids(obj))
                    if k == 1:
                        x[:] = np.nan
            fit = training_blocks(t, 1., 1, orientation)
            self.assertTrue(all(np.isfinite(v).all() for _, _, row in fit for v in row.values()))
            self.assertEqual(base, blocked_fit(fit))

    def test_verify_every_archived_dual(self):
        stored = json.loads((HERE / "certificate.json").read_text())
        checked = run(stored)
        self.assertEqual(len(checked), 9)
        for row in checked:
            self.assertGreater(row["body_margin"], 0.)
            self.assertGreater(row["support_margin"], 0.)

    def test_replay(self):
        import evaluate
        import stress
        def close(x, y):
            if isinstance(x, dict):
                self.assertEqual(x.keys(), y.keys())
                for key in x:
                    close(x[key], y[key])
            elif isinstance(x, (list, tuple)):
                for a, b in zip(x, y, strict=True):
                    close(a, b)
            elif isinstance(x, float):
                self.assertAlmostEqual(x, y, delta=2e-5*max(1., abs(y)))
            else:
                self.assertEqual(x, y)
        close(evaluate.evaluate(), self.archive)
        close(dict(partition=stress.partition_test(self.params, self.tables, self.inputs),
                   blocked=stress.blocked_test(self.params, self.tables, self.inputs)),
              json.loads((HERE / "stress.json").read_text()))


if __name__ == "__main__":
    unittest.main()
