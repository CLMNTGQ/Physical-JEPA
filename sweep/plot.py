"""Build the manuscript figure from the frozen result tables."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from common import ROOT
from joint import read


def data(name):
    return read(ROOT / "results" / f"{name}.csv")


ink = "#153447"
teal = "#006F68"
amber = "#A04B1D"
quiet = "#466275"
plt.rcParams.update(
    {
        "font.size": 9,
        "text.color": ink,
        "axes.labelcolor": ink,
        "axes.titlecolor": ink,
        "xtick.color": quiet,
        "ytick.color": quiet,
        "axes.edgecolor": "#c3d4d7",
        "axes.titleweight": "bold",
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)
folder = ROOT.parent / "paper" / "figures"
folder.mkdir(exist_ok=True, parents=True)

from common import LOADS, TILES
from matplotlib.colors import LinearSegmentedColormap

raw = [r for r in data("models") if r["actions"] == "all" and r["model"] == "paired_jepa"]
phys = [r for r in data("physical") if r["radius_mm"] == "10"]


def matrix(rows, name):
    return np.array([float(r[name]) for r in rows]).reshape(3, 12)


signal = matrix(phys, "rms_effect_mm")
delta = matrix(raw, "zero_minus_model_mm2")
doubled = matrix(raw, "ridge_minus_model_mm2") > 0
seq = LinearSegmentedColormap.from_list("signal", ["#F4F7F9", "#9FC9C7", "#00645C"])
fig, axs = plt.subplots(2, 1, figsize=(8.35, 3.8))
fig.subplots_adjust(left=0.094, right=0.995, top=0.88, bottom=0.146, hspace=0.79)
labels = ["A/A", "μ only", "τ only"] + [f"{t}\n{z:g}" for t, z, _ in TILES[3:]]
for i, ax in enumerate(axs):
    ax.set_title(
        [
            "A    Measured forward effect   /   RMS in mm",
            "B    Zero-change MSE minus paired JEPA MSE   /   mm²",
        ][i],
        loc="left",
        pad=8,
        fontsize=10,
    )
    if i == 0:
        ax.imshow(signal, cmap=seq, vmin=0, vmax=8, aspect="auto")
    else:
        classes = np.where(delta > 1e-10, 2, np.where(delta < -1e-10, 0, 1))
        ax.imshow(
            classes,
            cmap=matplotlib.colors.ListedColormap(["#f8eadd", "#edf2f5", "#c1e6de"]),
            aspect="auto",
            vmin=0,
            vmax=2,
        )
    for l, k in np.ndindex(3, 12):
        v = (signal, delta)[i][l, k]
        lab = (
            f"{v:.2f}"
            if i == 0
            else ("0" if abs(v) < 1e-10 else (f"{v:+.3f}" if 0 < v < 0.005 else f"{v:+.2f}"))
        )
        if i and v > 1e-10 and doubled[l, k]:
            lab += "*"
        color = (
            ("white" if v > 5.2 else ink)
            if i == 0
            else (teal if v > 0 else amber if v < 0 else quiet)
        )
        ax.text(
            k,
            l,
            lab,
            ha="center",
            va="center",
            color=color,
            fontsize=8.2,
            weight="bold" if i and v > 0 else "normal",
        )
    ax.set_yticks(range(3), [f"{l:g} g" for l in LOADS])
    ax.set_xticks(range(12), labels, fontsize=8)
    ax.tick_params(length=0, pad=4)
    for x in np.arange(0.5, 11.6, 1):
        ax.axvline(x, color="white", lw=2.8 if x in (2.5, 5.5, 8.5) else 0.7)
    for y in (0.5, 1.5):
        ax.axhline(y, color="white", lw=0.8)
    for spine in ax.spines.values():
        spine.set_visible(False)
fig.savefig(
    folder / "effect.pdf", bbox_inches="tight", pad_inches=0.045, metadata={"CreationDate": None}
)
