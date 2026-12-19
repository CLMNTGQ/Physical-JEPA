"""Vector figures for the P1b note. Run from the repository root."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from contact_data import Contact, EVAL_SEED, N, TAUS, RESULTS, routes

INK, TEAL, RUST, LINE = '#153447', '#006F68', '#B3431A', '#D6E1E3'
plt.rcParams.update({'font.size': 8.5, 'text.color': INK, 'axes.labelcolor': INK,
                     'xtick.color': INK, 'ytick.color': INK,
                     'axes.spines.right': False, 'axes.spines.top': False,
                     'axes.spines.left': False, 'axes.edgecolor': LINE,
                     'pdf.fonttype': 42, 'axes.axisbelow': True, 'xtick.major.size': 0,
                     'ytick.major.size': 0})


def finish(ax, title):
    ax.set_title(title, fontsize=9.6, weight='bold', loc='left', color=INK, pad=10)
    ax.grid(axis='y', color=LINE, lw=.58)


def contacts(dest):
    d = Contact(N, EVAL_SEED)
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.45))
    fig.subplots_adjust(left=.07, right=.97, top=.837, bottom=.32, wspace=.28)
    for h, color in enumerate([TEAL, RUST]):
        t = np.linspace(0., .8, 201)
        axes[0].plot(t, np.minimum(t/TAUS[h], 1.), color=color,
                     linestyle=['-', '--'][h], lw=2., label=f'Yield at {TAUS[h]:.2f} s')
        x = routes(d.support(h, False))[0, 0, 0, 1].reshape(8, 2)
        axes[1].plot(np.arange(9)/10, np.r_[0, np.linalg.norm(x, axis=1)],
                     color=color, marker=['o', 's'][h], linestyle=['-', '--'][h], lw=1.6, ms=3.)
    for ax, title in zip(axes, ['Applied drive / plateau', 'Displacement norm on A']):
        finish(ax, title)
        ax.set_xlim(0., .81)
        ax.set_xticks(np.arange(5)/5)
        ax.set_xlabel('Time from reset (s)', labelpad=3)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='lower center', frameon=False,
               ncol=2, bbox_to_anchor=(.5, -.01))
    fig.savefig(dest/'contact-loading.pdf', metadata={'CreationDate': None})
    plt.close(fig)


def shifts(dest):
    rows = pd.read_csv(RESULTS/'summary.csv')
    rows = rows[rows.train_q == .75].set_index(['eval_q', 'method'])
    fig, ax = plt.subplots(figsize=(7.1, 2.64))
    fig.subplots_adjust(left=.20, right=.945, bottom=.18, top=.78)
    for k, (method, label, color) in enumerate([('residual', 'Physical residual', TEAL),
                                                ('graph', 'Equal weights', '#607E8E'),
                                                ('adaptive', 'Previous JEPA', RUST)]):
        pts = rows.xs(method, level='method').sort_index().raw_fraction
        ax.plot(np.arange(3), pts, lw=2, marker=['o', 'D', 's'][k], ms=5.,
                color=color, label=label)
        for i, v in enumerate(pts):
            ax.text(i+.038, v+.032, f'{v:.2f}', color=color, weight='bold')
    ax.set_xlim(-.12, 2.32)
    ax.set_ylim(.1, 1.76)
    ax.set_xticks([0., 1., 2.], ['0.50  ·  independent', '0.75  ·  training relation', '1.00  ·  perfect link'])
    ax.set_yticks([.25, .50, .75, 1., 1.25, 1.5])
    ax.set_ylabel('Raw MSE / collision floor')
    ax.grid(axis='y', lw=.55, color=LINE)
    ax.legend(loc='lower center', bbox_to_anchor=(.47, 1.015), ncol=3, frameon=False)
    fig.savefig(dest/'contact-shift.pdf', metadata={'CreationDate': None})
    plt.close(fig)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--figures', type=Path, default=RESULTS.parents[1]/'paper')
    dest = p.parse_args().figures
    dest.mkdir(exist_ok=True, parents=True)
    contacts(dest)
    shifts(dest)
