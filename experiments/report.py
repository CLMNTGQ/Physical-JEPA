"""Audit archived tables and build vector figures for the manuscript."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from finite import ROOT, CUT, write_csv

RESULTS = ROOT/'results'
PALETTE = ['#006F68', '#B3431A', '#24394E', '#7592A0']
plt.rcParams.update({'font.size': 9, 'text.color': PALETTE[2], 'axes.labelcolor': PALETTE[2],
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.spines.left': False, 'axes.spines.bottom': False,
                     'xtick.color': '#42566A', 'ytick.color': '#42566A',
                     'xtick.major.size': 0, 'ytick.major.size': 0,
                     'font.family': 'DejaVu Sans', 'pdf.fonttype': 42})


def load(name):
    return pd.read_csv(RESULTS/(name+'.csv'))


def audit():
    from evaluate import interval
    from certificate import proof_checks
    proof_checks()
    cert = load('certificate')
    assert len(cert) == 120
    assert (cert.loc[cert.guaranteed == 1, 'exact_regret'] == .0625).all()
    path = load('interpolation')
    assert len(path) == 420
    cols = ['domain', 'method', 'seed']
    rates = load('substitution').set_index(cols).sort_index()
    assert np.allclose(rates.regret-rates.exact, rates.saved-rates.lost, atol=1e-8)
    for weight, frame in path.groupby('weight'):
        values = frame.set_index(cols).sort_index()
        assert values.index.equals(rates.index)
        assert np.allclose(values.mse, rates.forecast_mse*(1-weight)**2, atol=1e-9)
        assert np.allclose(values.regret-values.change, rates.regret, atol=1e-9)
        if weight == 1:
            assert np.allclose(values.regret, rates.exact, atol=1e-9)
    effects = load('effects').set_index('domain')
    test = load('mechanics_test')
    assert len(test) == 210 and len(load('finite_mlp')) == 170
    assert len(load('finite_table')) == 576 and len(load('order')) == 256
    assert not test.duplicated(['domain', 'method', 'seed']).any()
    assert test.correct.between(0, 1).all() and (test.regret >= 0).all()
    choices = load('selection').set_index('domain')
    ranking = []
    methods = 'cross predict paired average within inverse fork align_inv fork_align_inv pool'.split()
    dev = load('readout_dev').groupby(['domain', 'method']).mean(numeric_only=True)
    held = load('readout_test').groupby(['domain', 'method']).mean(numeric_only=True)
    for d in ('grasp', 'walk'):
        row = effects.loc[d]
        data = test[test.domain == d].groupby('method').regret.mean()
        assert abs(data[row.comparator]-data.cross-row['diff']) < 1e-8
        delta = load('paired_'+d).drop(columns='group').values.T
        assert delta.shape == (5, choices.loc[d, 'n_locked'])
        for key, value in interval(delta).items():
            assert abs(float(row[key])-value) < 1e-8
        a, b = dev.loc[d].loc[methods], held.loc[d].loc[methods]
        for metric in ('wrong', 'regret'):
            ranking.append(dict(domain=d, metric=metric,
                                agreement=spearmanr(a.agreement, -b[metric]).statistic,
                                negative_mse=spearmanr(a.pred_mse, b[metric]).statistic))
    write_csv('rankings.csv', ranking)
    print(pd.DataFrame(ranking).to_string(index=False))
    assert np.all(held.switch_floor <= held.regret+1e-8)
    print('Archived table and bootstrap checks passed.')


def finite(folder):
    mlp, table = load('finite_mlp'), load('finite_table')
    f, axes = plt.subplots(1, 2, figsize=(7.1, 2.67))
    f.subplots_adjust(left=.085, bottom=.31, right=.985, top=.86, wspace=.28)
    for ax, metric, y0, y1, title in zip(axes, ('share','regret'), (1,.0625),
            (0,.3125), ('A   Physical projection', 'B   First-choice regret')):
        ax.set_title(title, fontsize=10, loc='left', fontweight='bold', color=PALETTE[2])
        ax.set_xlim(.48, 1.015)
        ax.set_xticks([.5, .6, .7, .8, .9, 1.])
        ax.set_xlabel('Marker retention')
        ax.set_axisbelow(True)
        ax.grid(axis='y', color='#DFE6E9', lw=.6)
        ax.axvline(CUT, color='#7F8F9E', lw=.75, ls=(0, (2, 2)))
        ax.plot([.48, CUT, CUT, 1.015], [y0, y0, y1, y1],
                linestyle='--', lw=1.2, color=PALETTE[2], label='Population optimum')
        for h, data, name, lab, marker in [(0,table,'table8192','Table, 8,192 groups','o'),
                                           (1,mlp,'cross','Joint MLP, exact law','s')]:
            z = data[(data.method == name) & (data.k == 1) & (data.t >= .5)].groupby('t')[metric]
            x = z.mean().index.values
            ax.fill_between(x, z.min(), z.max(), color=PALETTE[h], alpha=.115, linewidth=0)
            ax.plot(x, z.mean(), color=PALETTE[h], marker=marker, markersize=4, lw=1.45,
                    label=lab, markeredgecolor='white', markeredgewidth=.4)
        if metric == 'share':
            ax.set_yticks([0,.25,.5,.75,1])
            ax.set_ylim(-.065,1.08)
        else:
            ax.set_yticks([.0625,.1875,.3125])
            ax.set_ylim(.045,.335)
    f.legend(*axes[0].get_legend_handles_labels(), loc='lower center',
             ncol=3, frameon=False, handlelength=2.2, columnspacing=1.4, fontsize=8.6)
    f.savefig(folder/'finite.pdf', metadata={'CreationDate': None})
    plt.close(f)


def physical(folder):
    df = load('mechanics_test')
    f, axes = plt.subplots(1, 2, figsize=(7.1, 2.56), sharex=True, sharey=True)
    f.subplots_adjust(left=.23, right=.985, top=.84, bottom=.25, wspace=.13)
    names = ['direct', 'labels128', 'trace', 'cross', 'predict', 'paired']
    labels = ['Cost, 512 groups', 'Cost, 128 groups', 'Trajectory', 'Replicated', 'Prediction only', 'Single pair']
    for ax, domain, label in zip(axes, ('grasp', 'walk'), ('A   Grasp', 'B   Alternating stance')):
        z = df[df.domain == domain].groupby('method').mean(numeric_only=True).loc[names]
        ax.set_title(label, loc='left', fontsize=10, fontweight='bold', color=PALETTE[2])
        for i, method in enumerate(names):
            p = 5-i
            a, b = 100*z.both_on_reversal.iloc[i], 100*z.false_switch.iloc[i]
            ax.hlines(p, min(a,b), max(a,b), color='#B2C7CA', lw=1)
            ax.scatter(a, p, color=PALETTE[0], s=32, label='Both correct on reversal' if i == 0 else None)
            ax.scatter(b, p, edgecolor=PALETTE[1], facecolor='white', s=21, marker='s',
                       label='Unnecessary switch' if i == 0 else None)
        ax.set_xticks([0,25,50,75,100], labels=['0','25','50','75','100%'])
        ax.set_yticks(range(6), labels=labels[::-1])
        ax.set_xlim(-4, 105)
        ax.set_ylim(-.5,5.5)
        ax.grid(axis='x', color='#E3ECEE', lw=.7)
        ax.set_axisbelow(True)
    f.legend(*axes[0].get_legend_handles_labels(), loc='lower center', ncol=2,
             frameon=False, columnspacing=2, fontsize=8.6)
    f.savefig(folder/'physical.pdf', metadata={'CreationDate': None})
    plt.close(f)


def substitution(folder):
    df = load('interpolation')
    f, axes = plt.subplots(1, 2, figsize=(7.1, 2.45))
    f.subplots_adjust(left=.126, right=.985, top=.84, bottom=.22, wspace=.28)
    for j, domain in enumerate(['grasp', 'walk']):
        ax = axes[j]
        rows = df[(df.domain == domain) & (df.method == 'cross')]
        curve = rows.pivot(index='weight', columns='seed', values='change')
        ax.set_title(['A   Grasp', 'B   Alternating stance'][j], loc='left',
                     fontsize=10, fontweight='bold', color=PALETTE[2])
        ax.grid(axis='y', color='#DFE6E9', lw=.6)
        ax.axhline(0, color=PALETTE[2], lw=.8, ls='--')
        ax.plot(curve.index, curve.values, color=PALETTE[j], alpha=.42, lw=.9)
        ax.plot(curve.index, curve.mean(1), color=PALETTE[j], lw=2.15, marker='o',
                markersize=4, markevery=5, markeredgecolor='white', markeredgewidth=.5)
        ax.set(xlim=(-.035, 1.035), ylim=(-.0255, .0205))
        ax.set_xticks([0., .25, .5, .75, 1.], ['0', '0.25', '0.50', '0.75', '1'])
        ax.set_yticks([-.02, -.01, 0., .01, .02])
        ax.set_xlabel('Weight on conditional mean')
    axes[0].set_ylabel('Change in regret')
    f.savefig(folder/'substitution.pdf', metadata={'CreationDate': None})
    plt.close(f)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--figures', type=Path, default=ROOT/'paper')
    args = p.parse_args()
    args.figures.mkdir(parents=True, exist_ok=True)
    audit()
    finite(args.figures)
    physical(args.figures)
    substitution(args.figures)
