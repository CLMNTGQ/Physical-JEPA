"""Vector artwork from archived evidence tables. No retraining."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

ROOT = Path(__file__).resolve().parents[2]
RESULT = ROOT/'results'/'evidence'
INK, GREEN, RUST, BLUE = '#153447', '#006F68', '#B3431A', '#6285A1'
plt.rcParams.update({'font.size': 8.5, 'text.color': INK, 'axes.labelcolor': INK,
                     'xtick.color': INK, 'ytick.color': INK, 'pdf.fonttype': 42,
                     'font.family': 'DejaVu Sans', 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.spines.bottom': False,
                     'axes.spines.left': False, 'xtick.major.size': 0, 'ytick.major.size': 0})


def finish(f, name):
    f.savefig(out/(name+'.pdf'), bbox_inches='tight', pad_inches=.025,
              metadata={'CreationDate': None, 'ModDate': None})
    plt.close(f)


def routes():
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 1.7), gridspec_kw={'wspace': .14})
    for ax, k, title in zip(axes, (3, 0, 1), ('Repeat', 'Distinct', 'Partial overlap')):
        ax.set(xlim=(-.38, 3.38), ylim=(-1.12, .86))
        ax.axis('off')
        ax.set_title(title, fontsize=9.5, weight='bold', loc='left')
        points = {}
        for direction in (1, -1):
            coords = []
            for j in range(4):
                y = 0 if j <= k or j == 3 else direction*.45
                coords.append((j, y))
                points[j, y] = ('B' if j % 2 == 0 else 'E')+str(
                    0 if j in (0, 3) else (1 if y >= 0 else 2))
            for j in range(3):
                ax.add_patch(FancyArrowPatch(coords[j], coords[j+1], arrowstyle='-',
                             connectionstyle=f'arc3,rad={.27*direction if j < k else 0}',
                             lw=1.8, color=GREEN if direction == 1 else RUST))
        for (x, y), name in points.items():
            ax.scatter([x], [y], s=344, marker='o' if name[0] == 'B' else 's',
                       color=INK if x in (0, 3) else '#E4EDF1', zorder=3)
            ax.text(x, y, name, color='white' if x in (0, 3) else INK, ha='center',
                    va='center', fontsize=7.6, weight='bold', zorder=4)
        ax.text(1.5, -.97, f'{6-k} unique pairs', ha='center', color=BLUE)
    finish(fig, 'evidence-paths')


def pilot():
    df = pd.read_csv(RESULT/'pilot_pairs.csv')
    df = df.query("metric=='contrast_mse' and comparison=='repeat_minus_distinct'")
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 1.84), gridspec_kw={'wspace': .31})
    for ax, name in zip(axes, ('spring', 'platform')):
        for noise, off, color, label in [(0, -.035, BLUE, 'Clean'), (.035, .035, GREEN, 'Noisy')]:
            t = df[(df.domain == name) & (df.noise == noise)]
            ax.errorbar(t.amplitude+off, t['mean'], yerr=1.96*t.se, ms=4, lw=1.6,
                        marker='o', label=label, color=color, capsize=3)
        ax.set_xticks([0., .5, 1.], ['None', 'Half', 'Full'])
        ax.set_xlim(-.12, 1.13)
        ax.set_ylim(-.024, .305)
        ax.set_title(name.capitalize(), loc='left', weight='bold', fontsize=9)
        ax.grid(axis='y', color='#CEDDE2', lw=.6)
    axes[0].set_ylabel('MSE reduction')
    axes[0].legend(loc='upper left', frameon=False, fontsize=8)
    finish(fig, 'evidence-pilot')


def confirmation():
    df = pd.read_csv(RESULT/'test_scores.csv')
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.0), gridspec_kw={'wspace': .35})
    for ax, name in zip(axes, ('spring', 'platform')):
        a = df.query("domain==@name and method=='adaptive' and length==7")
        ax.axhline(100*19/21, ls='--', lw=1, color=INK)
        for key, color, label in [(0, BLUE, 'Exact composition'), (1, RUST, 'Pair effect')]:
            sub = a[a.effect == key].set_index('design').loc[['repeat', 'partial', 'distinct']]
            ax.plot(np.arange(3), sub.coverage*100, marker='o', ms=4.5, lw=1.7,
                    color=color, label=label)
        ax.set_xticks([0, 1, 2], ['Repeat', 'Partial', 'Distinct'])
        ax.set_yticks([50, 60, 70, 80, 90, 100])
        ax.set(xlim=(-.16, 2.16), ylim=(48, 103))
        ax.grid(axis='y', color='#CEDDE2', lw=.5)
        ax.set_title(name.capitalize(), loc='left', weight='bold', fontsize=9)
    axes[0].set_ylabel('Coverage (%)')
    axes[1].legend(loc='lower center', frameon=False, fontsize=7.5, ncol=2,
                   handlelength=1, columnspacing=.7)
    finish(fig, 'evidence-coverage')


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--figures', type=Path, default=ROOT/'paper')
    out = cli.parse_args().figures
    out.mkdir(exist_ok=True, parents=True)
    routes()
    pilot()
    confirmation()
