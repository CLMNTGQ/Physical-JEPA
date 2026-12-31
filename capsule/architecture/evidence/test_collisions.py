"""Exhaustive zero-error partitions and independent certificate counting."""
from collections import defaultdict
from itertools import combinations, permutations, product
import json
import unittest

import numpy as np

from collisions import GROUPS, classes, count_ranges, remap, separation
from design import Z
from frozen import EPS, HERE, complete, packet


def partitions(n, prefix=(0,)):
    if len(prefix) == n:
        yield prefix
        return
    for v in range(max(prefix)+2):
        yield from partitions(n, prefix+(v,))


def exhaustive(t, body, support):
    single = defaultdict(set)
    double = defaultdict(set)
    for i, j, k in product(range(len(body)), range(len(support)), range(len(support))):
        for q in range(len(t)):
            a = int(t[q, i, j]-t[q, i, k])
            single[q, body[i], support[j], support[k]].add(a)
            for u in range(len(body)):
                z = int(a-t[q, u, j]+t[q, u, k])
                double[q, body[i], body[u], support[j], support[k]].add(z)
    def single_valued(d):
        return all(len(x) == 1 for x in d.values())
    def single_sign(d):
        return all(len({(v > 0)-(v < 0) for v in x}) == 1 for x in d.values())
    return single_sign(single), single_valued(single), single_sign(double), single_valued(double)


class CollisionTests(unittest.TestCase):
    def test_exact_classes(self):
        x = np.arange(4)
        rank = (x[:, None]+1)*np.array([0, 1, 1, 2])[None, :]
        offset = x[:, None]+np.array([2, 1, 1, 2])[None, :]
        cases = [np.array([rank]), np.array([offset]), np.array([rank, offset]),
                 np.random.default_rng(535).integers(0, 4, (2, 4, 4))]
        for t in cases:
            minima = {key: [5, 5] for key in classes(t)}
            for a, b in product(partitions(4), repeat=2):
                s1, v1, s2, v2 = exhaustive(t, a, b)
                self.assertEqual(s2, v2)
                for key, yes in zip(minima, (s1, v1, s2)):
                    if yes:
                        minima[key] = [min(v, len(set(code))) for v, code in zip(minima[key], (a, b))]
            self.assertEqual(classes(t), {k: tuple(v) for k, v in minima.items()})
        self.assertEqual(classes(cases[0])["signed_sign"], (1, 3))
        self.assertEqual(classes(cases[0])["double_sign_or_value"], (4, 3))

    def test_best_coverage_enumerated(self):
        n = 5
        for m in range(1, n+1):
            best = 0.
            for code in partitions(n):
                if len(set(code)) > m:
                    continue
                groups = defaultdict(list)
                for i, j in permutations(range(n), 2):
                    groups[code[i], code[j]].append(np.sign(i-j))
                covered = sum(len(v) for v in groups.values() if len(set(v)) == 1)
                best = max(best, covered/(n*(n-1)))
            self.assertAlmostEqual(best, separation(n, m))
        self.assertAlmostEqual(separation(64, 32), 62/63)
        self.assertAlmostEqual(separation(2, 8), 1)
        with self.assertRaises(ValueError):
            separation(1, 2)

    def test_monotone_and_additive_examples(self):
        x = np.arange(64.).reshape(32, 2)
        ordered = (x[:, None, :, None]+1)*(x[None, :, None, :]+1)
        additive = x[:, None, :, None]+x[None, :, None, :]
        self.assertAlmostEqual(count_ranges(ordered)["double"]["coverage"], (62/63)**2)
        self.assertEqual(count_ranges(additive)["double"]["coverage"], 0)

    def test_remapping_preserves_full_inputs(self):
        u = complete(packet(Z), "support")
        t = np.broadcast_to(np.arange(64).reshape(1, 32, 1, 2), (32, 32, 2, 2))
        for mode, last in (("five", 4), ("six", 5)):
            order = remap(t, mode)[0, :, 0, :]
            x = u.reshape(64, 6)[order]
            np.testing.assert_array_equal(x[:, :, [0, 1, 2, 3, last]], np.repeat(Z[:, None], 2, 1))
            self.assertEqual(len(np.unique(order)), 64)

    def test_full_count_independent(self):
        # Exhaustive 16-way assignment for a random table, using different indexing.
        rng = np.random.default_rng(985)
        x = rng.normal(size=(32, 32, 2, 2))
        r = count_ranges(x)
        signed = double = 0
        i, j = GROUPS.T
        for a in range(32):
            all_s = np.stack([x[a, i, z, s]-x[a, j, z, t]
                              for z, s, t in product(range(2), repeat=3)])
            signed += np.sum((all_s.min(0) > EPS) | (all_s.max(0) < -EPS))
            for b in range(a+1, 32):
                all_d = np.stack([x[a, i, z, s]-x[a, j, z, t]-x[b, i, w, s]+x[b, j, w, t]
                                  for z, w, s, t in product(range(2), repeat=4)])
                double += np.sum((all_d.min(0) > EPS) | (all_d.max(0) < -EPS))
        self.assertEqual(r["signed"]["decided"], 8*signed)
        self.assertEqual(r["double"]["decided"], 16*double)

    def test_aggregate_counts(self):
        d = json.loads((HERE/"collisions.json").read_text())
        for policy, data in d["transfer"].items():
            for kind, r in data.items():
                self.assertEqual(r["n"], r["decided"]+r["collisions"]+r["other_abstentions"])
                bound = separation(64, 32)**(1 if kind == "signed" else 2)
                self.assertAlmostEqual(bound, r["ceiling"])
                self.assertLessEqual(r["coverage"], bound)
                self.assertEqual(r["decided"], sum(row["pooled"][policy][kind]["decided"]
                                 for row in d["fits"] if row["seed"] != 1801))


if __name__ == "__main__":
    unittest.main()
