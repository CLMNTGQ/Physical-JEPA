"""Rebuild the figure from archived scores. Matplotlib is optional for replay."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
INK, GREY, AMBER, BLUE, GRID = "#192533", "#566676", "#c64c0d", "#245d85", "#dde2e8"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "svg.fonttype": "none",
                     "text.color": INK, "axes.labelcolor": GREY, "xtick.color": GREY,
                     "ytick.color": GREY, "svg.hashsalt": "capsule-24"})


def rows(name):
    with (HERE/"results"/(name+".csv")).open() as f:
        return list(csv.DictReader(f))


def draw():
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.2, 4.65))
    fig.subplots_adjust(left=.071, right=.972, top=.74, bottom=.225, wspace=.34)
    fig.text(.028, .91, "How much survives a four-byte capsule?", weight="bold", fontsize=17)
    fig.text(.029, .836, "384 reused families   /   6 fits   /   Signed support effect at 200 ms   /   Lower is better",
             color=GREY, fontsize=11)
    for ax in (a, b):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
        ax.set_axisbelow(True)
    a.set_title("Retaining the original forecast accuracy", loc="left", pad=10, weight="bold")
    a.grid(axis="y", color=GRID)
    a.set_ylabel("Worst RMSE ratio across four groups")
    a.set_xlabel("Bits per object", labelpad=6)
    rates = [4, 8, 16, 32, 64, 128]
    a.set_xticks(range(6), rates)
    a.set_yticks([1, 2, 3, 4], ["1×", "2×", "3×", "4×"])
    a.set_ylim(.77, 4.68)
    a.axhline(1.05, color=GREY, linewidth=1.1, linestyle=(0, (3, 3)))
    for name, label, c, marker in (("sensor_jepa", "Compress sensors", BLUE, "s"),
                                    ("interventions", "Compress JEPA codes", AMBER, "o")):
        row = next(r for r in rows("rates") if r["model"] == name and r["allocation"] == "response")
        y = [float(row[f"worst_ratio_{i}"]) for i in rates]
        a.plot(range(6), y, lw=2.1, marker=marker, markersize=6.6, markeredgecolor="white",
               markeredgewidth=.8, color=c, label=label)
    a.legend(frameon=False, loc="upper right", fontsize=10)
    a.annotate("32 bits", xy=(3, 1.014), xytext=(3.75, 2.25), ha="center",
               arrowprops=dict(arrowstyle="->", color=AMBER), color=AMBER, weight="bold")
    b.set_title("Predicting the change after a body swap", loc="left", pad=10, weight="bold")
    b.set_yticks([1, 0], ["Mixed", "Mobile"])
    b.set_xlabel("RMSE of the change in effect (mm)", labelpad=6)
    b.set_xlim(0, .54)
    b.set_ylim(-.5, 1.85)
    b.grid(axis="x", color=GRID)
    for i, (name, kind, rate, label, c) in enumerate((
            ("interventions", "response", 32, "32 bits", AMBER),
            ("interventions", "full", 0, "Full JEPA", BLUE),
            ("zero", "full", 0, "Zero change", "#95a3af"))):
        values = [float(next(r["change_mm"] for r in rows("scores") if r["panel"] == panel
                             and r["model"] == name and r["allocation"] == kind
                             and int(r["bits"]) == rate)) for panel in ("mixed", "mobile")]
        bars = b.barh(np.array([1., 0.])+(1-i)*.238, values, height=.185, color=c, label=label)
        b.bar_label(bars, fmt="%.3f", padding=4, fontsize=9.6)
    b.legend(frameon=False, loc="upper left", ncol=3, handlelength=1., columnspacing=1.3,
             borderaxespad=0, fontsize=9.4)
    fig.text(.03, .04, "Response allocation. The dashed line marks 5% degradation. The two panels share families.",
             fontsize=10, color=GREY)
    return fig


if __name__ == "__main__":
    draw().savefig(HERE/"rates.svg", metadata={"Date": None})
    svg = HERE/"rates.svg"
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines())+"\n")
