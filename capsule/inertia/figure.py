"""Reproduce the two matched comparisons in the report."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
INK, GREY, AMBER, BLUE, GRID = "#192533", "#566676", "#c64c0d", "#245d85", "#dde2e8"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "svg.fonttype": "none",
                     "text.color": INK, "axes.labelcolor": GREY, "xtick.color": GREY,
                     "ytick.color": GREY, "svg.hashsalt": "capsule-inertia"})


def read(name, panel, rule, metric):
    with (HERE/"results"/(name+".csv")).open() as f:
        return float(next(r[metric] for r in csv.DictReader(f) if
                          r.get("group", r.get("panel")) == panel and r["model"] == "interventions"
                          and r["block"] == "both" and r["bits"] == "16" and r["rule"] == rule
                          and r.get("arm", "proxy") == "proxy"))


def draw():
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.65))
    fig.subplots_adjust(left=.086, right=.985, top=.7, bottom=.22, wspace=.28)
    fig.text(.028, .91, "What should a 16-bit support capsule remember?", weight="bold", fontsize=17)
    fig.text(.028, .83, "Same body code and mass operator    /    384 reused families    /    6 fits    /    Lower is better",
             color=GREY, fontsize=11)
    panels = ("mixed", "mobile")
    labels = ("Compress context", "Encode curve", "Weight body changes")
    for j, ax in enumerate(axes):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=5)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=GRID)
        ax.set_yticks([1, 0], ["Mixed", "Mobile"])
        ax.set_ylim(-.48, 1.48)
        ax.set_title(("Faithfulness to the full operator", "Error against simulated physics")[j],
                     loc="left", pad=15, weight="bold")
        ax.set_xlabel(("Switch error across 17 anchors (mm per m/s)", "RMSE on the actual body swap (mm)")[j],
                      labelpad=8)
        ax.set_xlim(0, (7.85, 1.42)[j])
        for i, (rule, label, c) in enumerate(zip(("history", "ordinary", "weighted"), labels,
                                                 ("#8899a8", BLUE, AMBER), strict=True)):
            if j == 0:
                values = [read("fidelity", g, rule, "switch_rms") for g in panels]
                ax.set_xticks([0, 2, 4, 6])
            else:
                values = [read("scores" if i == 0 else "curve_scores", g,
                               "linear" if i == 0 else rule, "change_mm") for g in panels]
            bars = ax.barh(np.array([1., 0.])+(1-i)*.249, values, height=.193, color=c, label=label)
            ax.bar_label(bars, fmt="%.3f", padding=4, fontsize=9.6)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower left", bbox_to_anchor=(.017, .01),
               frameon=False, ncol=3, fontsize=10)
    return fig


if __name__ == "__main__":
    path = HERE/"comparison.svg"
    draw().savefig(path, metadata={"Date": None})
    path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines())+"\n")
