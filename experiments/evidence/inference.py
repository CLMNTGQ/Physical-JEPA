"""Locked endpoints. Families crossed with populations of training data and fits."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from benchmark import DOMAINS, RESULT
from evidence_score import METRICS, trials, read_scores, S
from evidence_net import TEST

# Selected on development with equal weight on distinct and repeated paths.
FORECAST = {('platform', 0): 'point', ('spring', 0): 'point',
            ('spring', 1): 'trace', ('platform', 1): 'coupled'}
CHOICE = {('platform', 0): ('point', 'direct'), ('spring', 0): ('point', 'direct'),
          ('spring', 1): ('law', 'direct'), ('platform', 1): ('pooled', 'regret')}
DRAWS = 20000


def check_selection():
    dev = pd.read_csv(RESULT/'dev_scores.csv')
    dev = dev[~dev.method.isin(['adaptive', 'exchange', 'independent', 'count'])]
    for key, group in dev.groupby(['domain', 'effect']):
        means = group.groupby('method')[['energy', 'regret', 'direct']].mean()
        assert means.energy.idxmin() == FORECAST[key]
        assert means[['regret', 'direct']].stack().idxmin() == CHOICE[key]


def bootstrap(a, seed):
    """Same family index across layouts, amplitudes, goals, models and fits."""
    p, n, k = a.shape
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(DRAWS//500):
        wp = rng.multinomial(p, np.full(p, 1/p), 500)/p
        wf = rng.multinomial(n, np.full(n, 1/n), 500)/n
        x = (wf @ a.transpose(1, 0, 2).reshape(n, p*k)).reshape(500, p, k)
        out.append(np.einsum('ip,ipk->ik', wp, x))
    return np.concatenate(out)


def comparisons(path, d):
    cache = {}
    def metric(method='adaptive', amp=None, design='partial', key='energy'):
        if method not in cache:
            cache[method] = read_scores(path, d, 'test', method).mean(1)
        if amp is None:
            return (metric(method, 0, design, key)+metric(method, 1, design, key))/2
        j = trials('test').index((7, amp, design))
        return cache[method][:, j, :, METRICS.index(key)]

    rows, values = [], []
    def add(test, x, y, criterion, margin, amp='mixed', base='none'):
        rows.append(dict(domain=d, test=test, effect=amp, comparator=base,
                         candidate=x.mean(), reference=y.mean(), criterion=criterion, margin=margin))
        if criterion == 'relative':
            diff = (1-margin)*y-x
        else:
            diff = y-x
        values.append(diff)

    for a in (0, 1):
        m = FORECAST[d, a]
        add('superiority', metric(amp=a), metric(m, a), 'relative', .05, a, m)
        name, endpoint = CHOICE[d, a]
        add('decision', metric(amp=a, key='regret'), metric(name, a, key=endpoint),
            'relative', .05, a, name+'_'+endpoint)
    for name in ('ungrouped', 'coupled', 'count', 'independent'):
        add('mechanism', metric(), metric(name), 'relative', .02, base=name)
    # This intervention only changes the input to the uncertainty scale.
    def penalty(layout):
        return metric('exchange', design=layout)-metric(design=layout)
    add('scale_exchange', metric(), metric('exchange'), 'positive', .005, base='exchange')
    add('specificity', penalty('repeat'), penalty('partial'), 'positive', .005, base='partial')
    add('negative_control', metric(design='repeat'), metric('exchange', design='repeat'),
        'equivalence', .003, base='exchange_repeat')
    for name in ('adaptive', 'point'):
        def advantage(a):
            return metric(name, a, 'repeat', 'contrast_mse')-metric(name, a, 'distinct', 'contrast_mse')
        add('diversity_interaction', advantage(0), advantage(1), 'positive', .03, base=name)
    target = np.full_like(metric(), (S-1)/(S+1))
    add('coverage', target, metric(key='coverage'), 'equivalence', .05, base='marginal')
    add('hidden_twins', target, metric(amp=1, key='twin_coverage'), 'equivalence', .05,
        amp=1, base='twin_coverage')
    a = np.stack(values, axis=-1)
    assert a.shape == (len(TEST), 1024, 15) and np.isfinite(a).all()
    draws = bootstrap(a, 640000+DOMAINS.index(d))
    tail = .05/(2*15*len(DOMAINS))
    lo, hi = np.quantile(draws, (tail, 1-tail), axis=0)
    for j, r in enumerate(rows):
        limit = r['margin']
        if r['criterion'] == 'relative':
            passed = lo[j] > 0
        elif r['criterion'] == 'positive':
            passed = lo[j] > limit
        else:
            passed = lo[j] > -limit and hi[j] < limit
        r.update(estimate=a[..., j].mean(), low=lo[j], high=hi[j], passed=int(passed))
    return rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--cache', type=Path, required=True)
    opt = cli.parse_args()
    check_selection()
    table = pd.DataFrame([row for d in DOMAINS for row in comparisons(opt.cache, d)])
    table.to_csv(RESULT/'decisions.csv', index=False, float_format='%.10g')
    print(table.round(6).to_string(index=False))
