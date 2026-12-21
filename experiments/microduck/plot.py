"""Replot measured contact rates, per-action effects and fitted contrasts."""

import csv
from argparse import ArgumentParser
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from evaluate import net_for, predict, write
from memory import EV, SEEDS, Data

INK = "#143446"
TEAL = "#006f68"
AMBER = "#ab4812"


def measurements(root, out, figdir):
    data = Data(root / "families")
    y = data.y[EV]
    main = data.history()[EV]
    pred = []
    for seed in SEEDS:
        mean, _, _, _ = predict(net_for(data, root, "sensor", seed), main)
        pred.append(data.physical(mean @ data.dec))

    def dx(y):
        return 1000 * (y[::2, 2, :, 0] - y[1::2, 2, :, 0])

    def rms(x):
        return np.sqrt(np.mean(x * x, axis=0))

    predicted = np.stack([dx(x) for x in pred])
    sim = dx(y)
    t = np.arange(1, 9) * 0.2
    simr = rms(sim)
    predr = np.mean([rms(x) for x in predicted], axis=0)
    error = np.mean([rms(x - sim) for x in predicted], axis=0)
    hits = np.array([(data.h[EV][::2, 2] <= tick).sum() for tick in range(10, 81, 10)])
    write(
        out,
        "time_course",
        [
            {
                "seconds": t[i],
                "families_in_contact_by_t": hits[i],
                "true_rms_mm": simr[i],
                "predicted_rms_mm": predr[i],
                "gap_rmse_mm": error[i],
            }
            for i in range(len(t))
        ],
    )
    with open(out / "actions.csv") as f:
        actions = list(csv.DictReader(f))
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.55), gridspec_kw={"width_ratios": [1, 1.3]})
    for a in ax:
        a.spines[["right", "left", "top"]].set_visible(False)
        a.spines["bottom"].set_color("#97abb2")
        a.tick_params(axis="both", colors=INK, length=0, pad=5)
        a.set_axisbelow(True)
        a.grid(axis="y", color="#d9e3e7")
    hit = np.array([int(r["hit"]) for r in actions])
    x = np.arange(len(hit))
    ax[0].bar(x, hit, color=[TEAL if j == 2 else "#91acb7" for j in x], width=0.73)
    for j, v in enumerate(hit):
        ax[0].text(j, v + 4, f"{v}", ha="center", color=INK, fontsize=10)
    ax[0].set(xticks=x, yticks=[0, 32, 64, 96, 128], ylim=(0, 150))
    ax[0].set_xlabel("Command index", color=INK, labelpad=9)
    ax[0].set_title("A    Families reaching the tile", loc="left", color=INK, weight="bold", pad=10)
    ax[1].plot(t, simr, color=TEAL, marker="o", label="Measured in MuJoCo", lw=2.3)
    ax[1].plot(t, predr, color=AMBER, marker="s", label="Predicted by memory", lw=2.3)
    for r, c in [(simr, TEAL), (predr, AMBER)]:
        ax[1].text(1.635, r[-1], f"{r[-1]:.2f}", color=c, va="center", weight="bold")
    ax[1].set(xticks=t, xlim=(0.16, 1.82), yticks=range(7), ylim=(-0.12, 6.1))
    ax[1].set_xlabel("Time from command onset (s)", color=INK, labelpad=9)
    ax[1].set_title(
        "B    RMS change in forward travel (mm)", loc="left", color=INK, weight="bold", pad=10
    )
    ax[1].legend(frameon=False, loc="upper left", labelcolor=INK)
    fig.tight_layout(pad=0.45, w_pad=2.5)
    fig.savefig(figdir / "contact.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--fig", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    measurements(args.root, args.out, args.fig)
