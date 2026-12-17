"""Audit the archived v2 summaries and render the main-text figures."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch
from report import PALETTE, plt, load, ROOT
from transfer_worlds import futures, FAMILIES

TEAL, RUST, INK, SLATE = PALETTE
SYSTEMS = {'push': 'Disk  /  sensors', 'spring': 'Spring  /  sensors', 'pixels': 'Disk  /  images'}


def audit():
    width = load('v2/test_fits').query("head == 'rbf'")
    assert len(width) == 120 and (width.mse > width.refined_mse).all()
    for r in load('v2/test_effects').query("head == 'rbf' and rule == 'refit'").itertuples():
        w = width[(width.domain == r.domain) & (width.config == r.config)]
        assert w.seed.nunique() == len(w) == 12
        np.testing.assert_allclose((w.refit-w.learned).mean(), r.effect, atol=1e-9)
    fit = load('v2/transfer_test_models')
    assert len(fit) == 48 and (fit.initial_latent > fit.updated_latent).all()
    scores = load('v2/transfer_test_scores').query("goal == 'peak'")
    effects = load('v2/transfer_effects')
    check = load('v2/score_check')
    swap = load('v2/swaps').query("head == 'rbf'")
    decisions = load("v2/decision_check")
    for system in SYSTEMS:
        s = scores[scores.system == system]
        assert s.groupby(['seed','method']).seconds.nunique().eq(2).all()
        d = s.groupby(['seed','method']).regret.mean().unstack()
        a = swap[swap.system == system].set_index('seed').sort_index()
        assert len(a) == len(d) == 16
        np.testing.assert_allclose(a[['00','10','11']], d[['base','updated','recalibrated']], atol=1e-9)
        np.testing.assert_allclose(a['10']+a['01']-a['00']-a['11'], a.interaction, atol=1e-9)
        for r in effects[effects.system == system].itertuples():
            delta = d[r.reference]-d.recalibrated
            np.testing.assert_allclose(delta.mean(), r.effect, atol=1e-9)
            assert int((delta > 0).sum()) == r.positive
            if r.comparison in ('head_repair', 'system_gain', 'extended'):
                c = check[(check.system == system) & (check.comparison == r.comparison)].iloc[0]
                np.testing.assert_allclose(c[['effect','low9875','high9875']].astype(float),
                                           [r.effect, r.low9875, r.high9875], atol=1e-8)
        e = decisions[decisions.system == system].set_index("seed").sort_index()
        assert len(e) == 16 and (e.decisions == 768).all()
        np.testing.assert_allclose(e.saved-e.lost, a.repair, atol=1e-9)
        assert (e.perfect_matched_selection <= d[["base","recalibrated"]].min(axis=1)+1e-9).all()
        m = d.mean()
        print(system, 'relative repair %.3f%%' % (100*(1-m.recalibrated/m.updated)))
    return swap


def save(fig, path):
    fig.savefig(path, metadata={'CreationDate': None, 'ModDate': None}, bbox_inches='tight',
                pad_inches=.025)
    plt.close(fig)


def interface(out):
    fig, ax = plt.subplots(figsize=(7.1, 1.53))
    ax.set(xlim=(0, 100), ylim=(0, 22))
    ax.axis('off')
    for pos, color, name, test, desc in [
        (0.5, INK, '1   Target', 'Which signal survives?', 'Project the cost onto z'),
        (35, TEAL, '2   Predictor', 'How close is p to z?', 'Update p with z frozen'),
        (69.5, RUST, '3   Cost decoder', 'Which plan wins?', 'Swap the two cost heads')]:
        ax.add_patch(FancyBboxPatch((pos, 2), 30, 18, linewidth=0, facecolor=color,
                                    alpha=.07, boxstyle='round,pad=0.15,rounding_size=1'))
        ax.text(pos+1.6, 15.9, name, fontsize=10, color=color, weight='bold')
        ax.text(pos+1.6, 10.1, test, fontsize=8.5, color=INK)
        ax.text(pos+1.6, 5.2, desc, fontsize=7.6, color=INK)
    for x in (30.7, 65.2):
        ax.annotate('', (x+3.9,11), (x,11), arrowprops=dict(arrowstyle='->', color=SLATE,
                    lw=1.1, shrinkA=0, shrinkB=0))
    save(fig, out/'interface.pdf')


def dynamics(out):
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 1.83), gridspec_kw={'wspace': .35})
    for ax, d, title in zip(axes, ['push', 'spring'], ['Disk path  /  y (m)', 'Spring force  /  N']):
        trace = futures(d, 'dev', FAMILIES['dev'])[0][0, 1]
        ax.set_title(title, fontsize=9, loc='left', weight='bold', pad=6)
        ax.grid(axis='y', color='#DAE4E8', linewidth=.55)
        ax.axhline(0, color=SLATE, lw=.5)
        for idx, (plan, hue, marker) in enumerate(zip(trace, [TEAL, RUST, INK, '#9373AB'], 'os^D')):
            x, y = ((.45*plan[:, 0], .30*plan[:, 1]) if d == 'push' else
                    (np.linspace(1.4/8, 1.4, 8), 16*plan[:, 3]))
            ax.plot(np.r_[0, x], np.r_[0, y], color=hue, lw=1.4, marker=marker,
                    markersize=3.0, label=f'Plan {idx+1}')
        ax.set_xlabel('x (m)' if d == 'push' else 'Time (s)', fontsize=8)
        ax.tick_params(labelsize=8)
        ax.set_xlim(-.04, 1.46)
        ax.set_xticks([0., .35, .70, 1.05, 1.4])
    axes[0].set_aspect('equal', adjustable='box')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center', ncol=4, frameon=False,
               bbox_to_anchor=(.5, 1.24), fontsize=8)
    save(fig, out/'dynamics.pdf')


def seeds(swap, out):
    fig, axes = plt.subplots(1, 3, figsize=(7.25, 2.08), gridspec_kw={'wspace': .39})
    for ax, (system, title) in zip(axes, SYSTEMS.items()):
        y = 1000*swap[swap.system == system][['00','10','11']].values
        ax.set_title(title, fontsize=8.8, weight='bold', loc='left', pad=8)
        ax.grid(axis='y', color='#DAE4E8', linewidth=.55)
        ax.plot(y.T, color=SLATE, alpha=.5, linewidth=.78)
        ax.plot(y.mean(0), color=INK, lw=2.2)
        ax.scatter(np.arange(3), y.mean(0), c=[INK, RUST, TEAL], s=34, zorder=4, edgecolor='white', lw=.55)
        ax.set_xticks([0,1,2], ['Initial', 'Old head', 'Refit'])
        ax.tick_params(labelsize=7.5)
        ax.set_xlim(-.15,2.15)
        ax.set_ylim(bottom=0)
        ax.set_yticks([0,3,6,9,12] if system=='spring' else [0,50,100,150,200,250])
    axes[0].set_ylabel('Mean regret  ×  1,000', fontsize=8)
    save(fig, out/'versions.pdf')


if __name__ == '__main__':
    args = argparse.ArgumentParser()
    args.add_argument('--figures', type=Path, default=ROOT/'paper')
    folder = args.parse_args().figures
    folder.mkdir(exist_ok=True, parents=True)
    data = audit()
    interface(folder)
    dynamics(folder)
    seeds(data, folder)
