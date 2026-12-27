"""Synthetic development controls plus independent checks of exposed historical data."""
from dataclasses import replace
import csv
import unittest

import numpy as np

from common import FIT, ROOT, bank
from interaction import collisions, effects, folds, readout, truth
from pilot_contract import (Exposure, SOURCE_ACTIONS, audit_exposure, numerical_screen,
                            rectangle, source_tensor)
from source_audit import inputs


BODIES = ("light", "heavy")
FLOORS = ("fast", "slow")
BRIDGES = (("a", "x"), ("b", "y"), ("c", "z"))


def manifest():
    rows = [Exposure(stage, "fit", "0", "a", "x") for stage in ("normalize", "fit", "readout")]
    rows += [Exposure(stage, "tune", "1", "a", "x") for stage in ("tune", "calibrate")]
    return rows + [Exposure("evaluate", "dev", r, b, s) for r in ("2", "3")
                   for b, s in sorted(rectangle(BODIES, FLOORS))]


def table(name):
    with (ROOT / "interaction" / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


class Contract(unittest.TestCase):
    def test_exposure(self):
        rows = manifest()
        self.assertEqual(audit_exposure(rows, BODIES, FLOORS), ("dev",))
        for i in range(5):
            for b, s in rectangle(BODIES, FLOORS):
                changed = rows.copy()
                changed[i] = replace(rows[i], body=b, surface=s)
                with self.assertRaises(ValueError):
                    audit_exposure(changed, BODIES, FLOORS)
        for extra in [replace(rows[0], family="tune"), replace(rows[3], reset_lineage="0"),
                      replace(rows[-1], stage="confirmation")]:
            with self.assertRaises(ValueError):
                audit_exposure(rows + [extra], BODIES, FLOORS)
        with self.assertRaises(ValueError):
            audit_exposure(rows[:-1], BODIES, FLOORS)

    def test_isolation(self):
        lib = {}
        clock = np.arange(20, 2401, 20)
        for other, ref in BRIDGES:
            for body, surface in [("light", ref), (other, ref), (other, "fast")]:
                for a in SOURCE_ACTIONS:
                    lib[body, surface, a] = clock, np.full((120, 20), float(len(lib)))
        def read():
            return source_tensor(lib, "light", "fast", BRIDGES, BODIES, FLOORS)
        before = read()
        self.assertEqual(before.shape, (3, 3, 2, 120, 20))
        np.testing.assert_array_equal(before[..., 0, 0].ravel(), np.arange(18))
        for key in rectangle(BODIES, FLOORS) | {("a", "slow"), ("heavy", "x")}:
            for a in SOURCE_ACTIONS:
                lib[*key, a] = None  # forbidden candidates would fail if read
        before.setflags(write=False)
        np.testing.assert_array_equal(read(), before)
        with self.assertRaises(ValueError):
            source_tensor(lib, "light", "fast", (("a", "slow"), *BRIDGES[1:]), BODIES, FLOORS)
        for t, arr in [(clock+1, np.zeros((120,20))), (clock, np.zeros((120,21))),
                       (clock, np.full((120,20), np.nan)), (clock[::10], np.zeros((12,20)))]:
            lib["a", "fast", 2] = t, arr
            with self.assertRaises(ValueError):
                read()

    def test_screen(self):
        families = ("a", "b", "c")
        x = np.zeros((3, 2, 2, 2, 2, 8, 4, 2))
        def evaluate():
            return numerical_screen(x, families, upstream_passed=True)
        self.assertEqual(numerical_screen(None, (), upstream_passed=False)["decision"], "hold_simulator")
        x[:, :, :, :, 0, :, -1, 0] = 4
        self.assertEqual(evaluate()["decision"], "hold_interaction")  # load-independent shift
        x[:, :, :, 1, 0, :, -1, 0] += 3
        self.assertEqual(evaluate()["decision"], "audit_sources_only")
        self.assertEqual(evaluate()["lower_mm2"], 9.)
        x[:, 1, :, 1, 0, :, -1, 0] -= 6
        self.assertEqual(evaluate()["decision"], "hold_interaction")
        self.assertEqual(evaluate()["sensitivity_mm2"], 36.)
        x[0] = np.nan
        with self.assertRaises(ValueError):
            evaluate()

    def test_held_cells(self):
        used = set()
        for fit, held, keep, query in folds():
            self.assertFalse(set(fit) & set(held))
            self.assertEqual(set(keep), set(range(36)) - set(query))
            self.assertEqual(query.tolist(), [0, query[1], 24, 24+query[1]])
            used.update((int(f), int(query[1])) for f in held)
        self.assertEqual(len(used), 352)

    def test_reader_preserves_query_isolation(self):
        rng = np.random.default_rng(92)
        x, y = [rng.normal(size=(32, 36, 2, 8, 2)) for _ in range(2)]
        base = readout(x, y, [x])[0, :16, 5].copy()
        test = x.copy()
        cells = [0, 6, 24, 30]
        x[16:, cells] = 1e5
        y[:16] = -1e5
        y[16:, cells] = 1e5
        test[:16, 30] = -1e5
        after = readout(x, y, [test])[0, :16, 5]
        for load, tile in [(0, 0), (0, 1), (1, 0)]:
            np.testing.assert_array_equal(base[:, load, tile], after[:, load, tile])

    def test_archive_bound(self):
        xy = bank(ROOT / "bank")["xy"][FIT:].astype(float) * 1000
        def gaps(k):
            return xy[:, k, :, :1, :, 0] - xy[:, k, :, 1:, :, 0]
        g = (gaps(2)-gaps(0)).swapaxes(1, 2)
        np.testing.assert_array_equal(effects(truth(xy))[1], g)
        h = inputs()
        rows = table("collisions")
        self.assertEqual(len(rows), 8)
        for n, r in enumerate(rows, 1):
            pairs = [(f, j-1) for f in range(32) for j in range(1, 12) if all(
                np.array_equal(h[f, m, 0, ..., :n, :], h[f, m, j, ..., :n, :]) for m in (0, 2))]
            self.assertEqual(len(pairs), int(r["identical"]))
            value = np.sqrt(sum(np.mean(g[f, j]**2) for f, j in pairs) / 352)
            self.assertAlmostEqual(value, float(r["rmse_floor_mm"]), places=8)

    def test_archive_uncertainty(self):
        families = table("families")
        series = {}
        for r in table("summary"):
            key = r["model"], r["metric"]
            group = [v for v in families if (v["model"], v["metric"]) == key]
            self.assertEqual([int(v["family"]) for v in group], list(range(320,352)))
            series[key] = np.array([float(v["mse_mm2"]) for v in group])
            self.assertAlmostEqual(np.sqrt(series[key].mean()), float(r["rmse_mm"]), places=7)
        index = np.random.default_rng(72130001).integers(0, 32, (5000, 32))
        for r in table("contrasts"):
            delta = series[r["first"], r["metric"]] - series[r["reference"], r["metric"]]
            np.testing.assert_allclose([float(r[k]) for k in ("delta_mm2","low","high")],
                                       [delta.mean(), *np.quantile(delta[index].mean(1), [.025, .975])],
                                       atol=1e-7)

    def test_launch_check(self):
        rows = table("launch_check")
        target = float(rows[0]["rmse_mm"]) ** 2
        for r in rows:
            delta = float(r["amplitude_mm"])**2 - 2*float(r["product_mm2"])
            self.assertAlmostEqual(delta, float(r["delta_mm2"]), places=7)
            self.assertAlmostEqual(target + delta, float(r["rmse_mm"])**2, places=7)
            if r["pairing"] == "same" or r["model"] in ("forecast", "mask_body", "mask_floor"):
                pooled, = [v for v in table("summary") if v["metric"] == "interaction"
                           and v["model"] == r["model"]]
                self.assertEqual(pooled["rmse_mm"], r["rmse_mm"])

    def test_reader_orientation(self):
        # Independent augmented least-squares fit for one fold, one action and both loads.
        rng = np.random.default_rng(80)
        x, y = [rng.normal(size=(32, 36, 2, 8, 2)) for _ in range(2)]
        estimate = readout(x, y, [x])[0]
        cells = [0, 7, 24, 31]
        tr = [(f,c,r,4) for f in range(16, 32) for c in range(36) if c not in cells for r in range(2)]
        a, b = [np.stack([v[t] for t in tr]) for v in (x, y)]
        mu, scale = a.mean(0), a.std(0) * np.sqrt(2)
        design = np.vstack(((a-mu)/scale, np.eye(2)*np.sqrt(.05)))
        response = np.vstack((b-b.mean(0), np.zeros((2,2))))
        w = np.linalg.lstsq(design, response, rcond=None)[0]
        for j,c in enumerate(cells):
            for r in range(2):
                direct = b.mean(0) + ((x[3,c,r,4] - mu)/scale) @ w
                np.testing.assert_allclose(direct, estimate[3,6,j//2,j%2,r,4], atol=1e-10)
