"""Build the two vector figures for paper/action-limits.tex."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from design import Design, RESULTS, LEVELS, SIGNS
from controls import masks

INK, TEAL, RUST, GRID = '#153447', '#006F68', '#B3431A', '#D6E1E3'
plt.rcParams.update({'font.size': 8.6, 'text.color': INK, 'axes.labelcolor': INK,
                     'xtick.color': INK, 'ytick.color': INK, 'axes.spines.right': False,
                     'axes.spines.top': False, 'axes.spines.left': False,
                     'axes.edgecolor': GRID, 'pdf.fonttype': 42, 'axes.axisbelow': True,
                     'xtick.major.size': 0, 'ytick.major.size': 0})


def finish(ax, title):
    ax.set_title(title, fontsize=9.4, weight='bold', loc='left', color=INK, pad=9)
    ax.grid(axis='y', color=GRID, lw=.55)
    ax.set_xlim(left=0)


def traces(out):
    d = Design()
    curves = []
    for s in SIGNS:
        m = d.memory(1., s, 'informative')
        single, lat = masks(m)
        c = np.argmax(single[0])
        b = np.argmax(lat[0] & ~single[0])
        curves.append([m.positions[0, b, 0, 1], m.positions[0, c, 0, 1], d.truth(s)[0, 1]])
    x = np.linalg.norm(np.array(curves).reshape(2, 3, 8, 2), axis=-1)
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.25), sharey=True)
    fig.subplots_adjust(left=.106, right=.985, bottom=.31, top=.84, wspace=.17)
    for k, (ax, name) in enumerate(zip(axes, ['Shared surface', 'Separate surface', 'Unseen target'])):
        for i, (color, style, text) in enumerate([(TEAL, '-', 'Lower gain'), (RUST, '--', 'Higher gain')]):
            ax.plot(np.arange(9)/10, np.r_[0, x[i, k]], ls=style, lw=2.3 if i == 0 else 1.65,
                    color=color, label=text)
        ax.set_xticks([0., .2, .4, .6, .8])
        ax.set_xlim(0., .8)
        ax.set_ylim(0, 1.08*x.max())
        finish(ax, name)
    axes[0].set_ylabel('Displacement norm')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='lower left', frameon=False, ncol=2,
               bbox_to_anchor=(.08, .01))
    fig.text(.985, .067, 'Time from reset (s)', ha='right')
    fig.savefig(out/'action-traces.pdf', metadata={'CreationDate': None})
    plt.close(fig)


def sweep(out):
    def series(name, layout, key):
        frame = pd.read_csv(RESULTS/(name+'.csv'))
        mask = (frame.layout == layout) & (frame.arm == 'noisy')
        if name == 'scores':
            mask &= frame.method == 'prefer_C'
        q = frame[mask].copy()
        q['c'] = pd.to_numeric(q['case'], errors='coerce')
        return q.dropna(subset=['c']).set_index('c').loc[list(LEVELS), key].to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.63))
    fig.subplots_adjust(left=.079, right=.976, bottom=.31, top=.85, wspace=.24)
    for layout, label, color, marker in [('redundant', 'Redundant', RUST, 'o'),
                                          ('informative', 'Informative', TEAL, 's')]:
        axes[0].plot(np.array(LEVELS)*100, series('scores', layout, 'raw_lat')*1.e6,
                     marker=marker, markersize=4, color=color, label=label, lw=1.6)
        axes[1].plot(np.array(LEVELS[-5:])*100, series('bounds', layout, 'sign_error')[-5:]*100,
                     marker=marker, markersize=4, color=color, label=label, lw=1.6)
    finish(axes[0], 'Lateral MSE × 10⁶')
    finish(axes[1], 'Oracle sign error (%)')
    for ax, left, ticks in zip(axes, [0, 75], [np.arange(0, 101, 25), [75, 80, 85, 90, 95, 100]]):
        ax.set_xlabel('Shared compensation (%)', labelpad=3)
        ax.set_xlim(left-.7, 100.7)
        ax.set_xticks(ticks)
    axes[0].set_ylim(-12, 439)
    axes[1].set_ylim(-1.3, 53)
    axes[0].set_yticks([0, 100, 200, 300, 400])
    fig.legend(*axes[0].get_legend_handles_labels(), loc='lower center', frameon=False, ncol=2,
               bbox_to_anchor=(.5, -.005))
    fig.savefig(out/'action-sweep.pdf', metadata={'CreationDate': None})
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--figures', type=Path, default=RESULTS.parents[1]/'paper')
    out = parser.parse_args().figures
    out.mkdir(parents=True, exist_ok=True)
    traces(out)
    sweep(out)
