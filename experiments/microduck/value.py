"""Exploratory value of knowing just the tile, given both possible outcome matrices."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from evaluate import GOALS, costs, write
from memory import EV, Data


def run(root, out):
    d = Data(root / "families")
    C = costs(d.y[EV, :, -1, :2]).reshape(-1, 2, 8, len(GOALS))
    fixed = C.mean(1).min(1)
    informed = C.min(2).mean(1)
    delta = fixed - informed
    assert (delta >= -1.0e-5).all()
    diff = C.argmin(2)[:, 0] != C.argmin(2)[:, 1]
    rng = np.random.default_rng(6014)
    indices = rng.integers(len(C), size=(10000, len(C)))
    summary = []
    for j in range(len(GOALS) + 1):
        if j == len(GOALS):
            gap = delta.mean(1)
            changed = diff.any(1)
            label = "all"
        else:
            gap = delta[:, j]
            changed = diff[:, j]
            label = "/".join(str(int(v)) for v in GOALS[j])
        lo, hi = np.quantile(gap[indices].mean(1), [0.025, 0.975])
        summary.append(
            {
                "goal_mm": label,
                "changed_families": changed.sum(),
                "mean_value_mm": gap.mean(),
                "lo95": lo,
                "hi95": hi,
                "maximum_mm": gap.max(),
            }
        )
    write(out, "information", summary)
    write(
        out,
        "information_families",
        [
            {
                "family": 320 + i,
                "goal": g,
                "choice_A": int(C[i, 0, :, g].argmin()),
                "choice_B": int(C[i, 1, :, g].argmin()),
                "joint": int(C[i, :, :, g].mean(0).argmin()),
                "cost_without_mm": fixed[i, g],
                "cost_with_mm": informed[i, g],
                "value_mm": delta[i, g],
            }
            for i in range(len(C))
            for g in range(len(GOALS))
        ],
    )


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    run(a.root, a.out)
