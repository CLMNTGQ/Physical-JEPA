"""Additional breakdown by action, plus independent effect and loss checks."""

import argparse
from pathlib import Path

import numpy as np
from common import FIT, bank, save
from joint import read


def audit(src, out):
    xy = bank(src)["xy"][FIT:].astype(float)[..., 0] * 1000.0
    # Independent layout [family,load,repeat,tile,action].
    y = xy[:, :, :, :1] - xy
    rows = []
    pred = {"zero": np.zeros((1, 32, 3, 12, 8))}
    for name in ("baseline", "jepa", "paired_jepa", "fixed_teacher", "direct_xy"):
        with np.load(src.parent / "results" / f"{name}.npz") as raw:
            for m, arr in raw.items():
                pred[m] = arr[:, :, :, :1, :, 0] - arr[..., 0]
    scores = {r["model"]: r for r in read(out / "summary.csv") if r["actions"] == "all"}
    for m, z in pred.items():
        err = z[:, :, :, None, :, :] - y[None, ...]
        per_seed = np.mean(err**2, axis=(1, 2, 3, 4, 5)) ** 0.5
        np.testing.assert_allclose(per_seed.mean(), float(scores[m]["rmse_mm"]), rtol=1.0e-8)
        for a in range(8):
            rows.append(
                dict(
                    model=m,
                    command=a,
                    measured_rms_mm=np.sqrt((y[..., a] ** 2).mean()),
                    predicted_rms_mm=np.sqrt((z[..., a] ** 2).mean((1, 2, 3))).mean(),
                    signed_effect_rmse_mm=np.sqrt((err[..., a] ** 2).mean((1, 2, 3, 4))).mean(),
                )
            )
    save(out / "actions.csv", rows)
    for r in read(out / "physical.csv"):
        excess = float(r["rms_effect_mm"]) ** 2 - float(r["repeat_effect_mm"]) ** 2
        np.testing.assert_allclose(excess, float(r["signal_excess_mm2"]), atol=1e-7)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("bank", type=Path)
    p.add_argument("results", type=Path)
    a = p.parse_args()
    audit(a.bank, a.results)
