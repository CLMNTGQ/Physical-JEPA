"""Scientific plates from the logged poses for the first development family."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
from bank import DEV, INDEX, TARGET, settings

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.image import imread

INK = "#143446"
TEAL = "#006f68"
AMBER = "#ab4812"


def panels(root, out):
    f = DEV.start
    log = np.load(root / "families" / f"{f:04d}.npz")
    load = settings(f)[0][0] * 1000
    out.mkdir(exist_ok=True, parents=True)
    fig = plt.figure(figsize=(13, 6.83))
    for row, w in enumerate([0, 1]):
        j = INDEX[TARGET, w, 2]
        name = ["Tile A    /    20 ms, friction 1.00", "Tile B    /    65 ms, friction 0.55"][w]
        col = [TEAL, AMBER][w]
        y = 1 - row * 0.5
        fig.text(0.008, y - 0.046, name, color=col, weight="bold", size=16)
        fig.text(
            0.992,
            y - 0.046,
            f"MicroDuck   +{load:.1f} g     /     first foot contact by {log['hit'][j] * 0.02:.2f} s",
            color=INK,
            size=13,
            ha="right",
        )
        for k, t in enumerate([0, 3, 5, 7]):
            x = 0.007 + k * 0.248
            ax = fig.add_axes([x, y - 0.428, 0.242, 0.366])
            ax.imshow(imread(root / "frames" / f"frame-{TARGET}-{w}-{t}.jpg"))
            ax.axis("off")
            v = log["traces"][j, t, 0] * 1000
            fig.text(
                x + 0.121,
                y - 0.468,
                f"{0.2 * (t + 1):.1f} s    /    {v:.1f} mm",
                size=14,
                ha="center",
                color=INK,
            )
    fig.savefig(out / "microduck.jpg", dpi=180, pil_kwargs={"quality": 94, "subsampling": 0})
    plt.close(fig)
    fig = plt.figure(figsize=(13, 3.55))
    history = [
        (0, -1, "1   Loaded on R"),
        (1, -1, "2   Empty on R"),
        (2, 1, "3   Empty on B"),
        (TARGET, 1, "?   Loaded on B"),
    ]
    for k, (i, w, label) in enumerate(history):
        x = 0.006 + k * 0.249
        ax = fig.add_axes([x, 0.17, 0.241, 0.71])
        ax.imshow(imread(root / "frames" / f"frame-{i}-{w}-7.jpg"))
        ax.axis("off")
        fig.text(
            x + 0.12,
            0.918,
            label,
            size=16,
            ha="center",
            weight="bold",
            color=TEAL if k < 3 else AMBER,
        )
        fig.text(
            x + 0.12,
            0.054,
            "Observed history" if k < 3 else "Held out for scoring",
            size=14,
            ha="center",
            color=INK,
        )
    fig.savefig(out / "histories.jpg", dpi=175, pil_kwargs={"quality": 94, "subsampling": 0})
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    panels(args.root, args.out)
