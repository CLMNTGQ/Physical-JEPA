"""Offline diagnostic invariants, frozen scores and family split checks."""
import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from common import ROOT, save
from source_audit import classify, inputs, masks, source_rows

OUT = ROOT / "diagnostic"


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


class Check(unittest.TestCase):
    def test_isolation(self):
        rng = np.random.default_rng(42)
        train = rng.normal(size=(16, 12, 4))
        test = rng.normal(size=(16, 12, 4))
        original = classify(train, test)
        test[1:] *= -100
        test[0, 1:] += 1e5
        self.assertEqual(original[0, 0], classify(train, test)[0, 0])
        train[:, 1:] = train[:, :1]
        self.assertFalse(classify(train, test).any())

    def test_sources(self):
        h = inputs()
        rows = list(source_rows(h))
        self.assertEqual([x["distinct"] for x in rows[:8]], [0] * 8)
        self.assertEqual([x["distinct"] for x in rows[8:]], [0, 0, 55, 55, 253, 264, 352, 352])
        with tempfile.TemporaryDirectory() as tmp:
            for name, result in [("sources.csv", rows), ("masks.csv", list(masks(h)))]:
                path = Path(tmp) / name
                save(path, result)
                self.assertEqual(path.read_bytes(), (OUT / name).read_bytes())

    def test_scale_bound(self):
        import scale_bound
        scale_bound.checks()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scaling.csv"
            save(path, list(scale_bound.rows()))
            self.assertEqual(path.read_bytes(), (OUT / path.name).read_bytes())

    def test_tables(self):
        trace = read(OUT / "traces.csv")
        self.assertEqual([int(r["family"]) for r in trace], list(range(320, 352)))
        self.assertEqual(trace[:2], read(OUT / "pilot/traces.csv"))
        rows = read(OUT / "teacher.csv")
        self.assertEqual(len(rows), 45)
        for r in rows:
            self.assertAlmostEqual(float(r["pred_rmse_mm"]) ** 2,
                                   float(r["teacher_rmse_mm"]) ** 2
                                   + float(r["pred_minus_teacher_rms_mm"]) ** 2
                                   + float(r["twice_cross_mm2"]), places=6)
        overall = [r for r in rows if r["command"] == "all"]
        for key, model in [("pred_rmse_mm", "paired_jepa"), ("direct_rmse_mm", "direct_xy")]:
            expected = next(r for r in read(ROOT / "results/summary.csv")
                            if r["actions"] == "all" and r["model"] == model)
            self.assertAlmostEqual(np.mean([float(r[key]) for r in overall]),
                                   float(expected["rmse_mm"]), places=7)
        keys = dict(zero="effect_rms_mm", forecast="pred_rmse_mm", teacher="teacher_rmse_mm",
                    other_reset_teacher="other_reset_teacher_rmse_mm", direct="direct_rmse_mm")
        loss = {k: np.mean([float(r[v]) ** 2 for r in overall]) for k, v in keys.items()}
        for r in read(OUT / "intervals.csv"):
            delta = loss[r["first"]] - loss[r["second"]]
            self.assertAlmostEqual(delta, float(r["mse_difference_mm2"]), places=7)
            self.assertLess(float(r["lower_mm2"]), delta)
            self.assertGreater(float(r["upper_mm2"]), delta)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
