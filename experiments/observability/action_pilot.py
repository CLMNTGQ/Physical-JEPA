"""Run the matched P0/P1 pilot. Execute with assertions enabled."""
import argparse
import csv
from collections import defaultdict
import hashlib
from pathlib import Path
import numpy as np
from scipy.special import ndtr
from design import (Design, N, LEVELS, SIGNS, W, LAYOUTS, NOISE, RESULTS, MENU, costs, regret)
from controls import predict, span

CASES = (*LEVELS, 'continuous', 'separate_bad', 'unknown', 'target_only')
METHODS = ('prefer_C', 'shared', 'mean')
ARMS = ('clean', 'noisy')


def posterior_fraction(d):
    """E[4p(1-p)] for matched Gaussians. The mixture reduces to a sech integral."""
    z = np.linspace(0., 9., 1801)
    density = np.sqrt(2/np.pi)*np.exp(-.5*z*z)
    out = np.zeros_like(d)
    zero = d == 0
    out[zero] = 1.
    keep = (d > 0) & (d < 80.)  # exp(-80**2/8) already underflows float64
    r = d[keep, None]
    out[keep] = np.exp(-r[:, 0]**2/8)*np.trapezoid(density/np.cosh(r*z/2), z, axis=1)
    return out


def sq(x):
    return np.mean(np.square(x), axis=-1)


def paired_stat(x):
    m = x.mean()
    w = 1.96*x.std(ddof=1)/np.sqrt(len(x))
    return dict(mean=m, low=m-w, high=m+w)


def same_inputs(pair):
    for a, b in zip(*pair):
        assert np.array_equal(a, b)


def evaluate(y, g, pred):
    err = pred-y
    c = [costs(t[:, 2:], g) for t in y]
    r = np.mean([regret(q, costs(p[:, 2:], g).argmin(-1)) for q, p in zip(c, pred)], axis=0)
    dynamic = (pred[1, :, 1]-pred[0, :, 1])
    target = y[1, :, 1]-y[0, :, 1]
    # Signed response along the true difference. A constant forecast gives zero.
    response = (dynamic*target).sum(-1)/(target*target).sum(-1)
    losses = dict(regret=r, response=response)
    for name, loss in (('raw', sq(err)), ('latent', sq(err@W))):
        x = loss.mean(0)
        losses[name+'_ax'] = x[:, 0]
        losses[name+'_lat'] = x[:, 1]
        losses[name+'_oblique'] = x[:, 2:].mean(1)
    assert all(v.shape == (N,) and np.isfinite(v).all() for v in losses.values())
    return losses


def floors(y, g):
    gap = y[1]-y[0]
    ca, cb = (costs(t[:, 2:], g) for t in y)
    switch = ca.argmin(1) != cb.argmin(1)
    lower = (.5*(ca+cb)).min(1)-.5*(ca.min(1)+cb.min(1))
    assert np.all(lower[~switch] == 0) and np.all(lower[switch] > 0)
    return sq(gap)/4, sq(gap@W)/4, lower, switch


def digest(*a):
    return hashlib.sha256(b''.join(np.ascontiguousarray(v).tobytes() for v in a)).hexdigest()


def inspect_half(d, rows):
    for steps in (1, 2):
        y = np.stack([d.truth(s, steps) for s in SIGNS])
        raw, latent, reg, switch = floors(y, d.goals)
        assert not raw[:, 0].any() and not latent[:, 0].any()
        assert raw[:, 1:].min() > 0 and latent[:, 1:].min() > 0
        for layout in LAYOUTS:
            pair = [d.memory(1., s, layout, steps) for s in SIGNS]
            if layout != 'informative':
                same_inputs(pair)
            for arm in ARMS:
                mem = pair if arm == 'clean' else [d.noisify(p) for p in pair]
                fore = np.stack([predict(m)['prefer_C'] for m in mem])
                loss = evaluate(y, d.goals, fore)
                rows.append(dict(steps=steps, layout=layout, arm=arm, n=N,
                                 raw_floor=raw[:, 1].mean(), latent_floor=latent[:, 1].mean(),
                                 switch_n=switch.sum(), regret_floor=reg.mean(),
                                 raw_lat=loss['raw_lat'].mean(), latent_lat=loss['latent_lat'].mean(),
                                 response=loss['response'].mean(), regret=loss['regret'].mean()))


def run(out):
    if not __debug__:
        raise RuntimeError('Run the pilot with assertions enabled')
    d = Design()
    y = np.stack([d.truth(s) for s in SIGNS])
    raw, latent, reg, switch = floors(y, d.goals)
    tables = defaultdict(list)
    for k in range(10):
        tables['actions'].append(dict(action=k, x=MENU[k, 0], y=MENU[k, 1],
            n=N, raw_floor=raw[:, k].mean(), latent_floor=latent[:, k].mean(),
            raw_nonzero=(raw[:, k] > 0).sum(), latent_nonzero=(latent[:, k] > 0).sum()))
    assert not raw[:, 0].any() and not latent[:, 0].any()
    assert raw[:, 1:].min() > 0 and latent[:, 1:].min() > 0
    tables['choice'].append(dict(n=N, switched=switch.sum(), fraction=switch.mean(),
        **paired_stat(reg), when_switched=reg[switch].mean(),
        goals_sha256=digest(d.goals), targets_sha256=digest(y), noise_sha256=digest(d.eps)))
    for case in CASES:
        results = {}
        for layout in LAYOUTS:
            clean = [d.memory(case, s, layout) for s in SIGNS]
            any_path, two_sources = span(clean[0])
            assert any_path.all() and (two_sources == (layout == 'informative')).all()
            delta = (clean[1].positions-clean[0].positions).reshape(N, -1)
            sep = np.linalg.norm(delta, axis=1)
            collision = case in ('unknown', 'target_only') or (case == 1. and layout != 'informative')
            assert np.all((sep == 0) == collision)
            for arm in ARMS:
                key = dict(case=case, layout=layout, arm=arm, n=N)
                mem = clean if arm == 'clean' else [d.noisify(p) for p in clean]
                if collision:
                    same_inputs(mem)
                # With a clean observation, non-identical alternatives are separable
                # by an oracle that knows both noiseless means.
                dist = sep/NOISE if arm == 'noisy' else np.where(sep > 0, np.inf, 0.)
                fraction = posterior_fraction(dist)
                tables['bounds'].append(dict(**key, equal_n=(sep == 0).sum(),
                    any_span_n=any_path.sum(), distinct_span_n=two_sources.sum(),
                    sign_error=ndtr(-dist/2).mean(), raw_lat=(fraction*raw[:, 1]).mean(),
                    latent_lat=(fraction*latent[:, 1]).mean(), raw_oblique=(fraction*raw[:, 2:].mean(1)).mean(),
                    latent_oblique=(fraction*latent[:, 2:].mean(1)).mean(),
                    collision_regret=reg.mean() if collision else 0.))
                forecasts = [predict(m) for m in mem]
                for method in METHODS:
                    p = np.stack([f[method] for f in forecasts])
                    if collision:
                        assert np.array_equal(*p)
                    loss = evaluate(y, d.goals, p)
                    results[layout, arm, method] = loss
                    tables['scores'].append(dict(**key, method=method,
                        **{k: v.mean() for k, v in loss.items()},
                        raw_fraction=loss['raw_lat'].mean()/raw[:, 1].mean(),
                        latent_fraction=loss['latent_lat'].mean()/latent[:, 1].mean()))
                    if collision:
                        assert (loss['raw_lat'] + 1.e-14 >= raw[:, 1]).all()
                        assert (loss['latent_lat'] + 1.e-13 >= latent[:, 1]).all()
                        assert (loss['regret'] + 1.e-14 >= reg).all()
                    if arm == 'clean' and layout == 'informative':
                        if (method == 'prefer_C' and case not in ('separate_bad', 'target_only', 'unknown')):
                            assert loss['raw_lat'].max() < 1.e-16
                        if case == 'unknown' and method == 'mean':
                            assert abs(loss['raw_lat']-raw[:, 1]).max() < 1.e-14
            if case == 1.:
                tables['inputs'].append(dict(layout=layout, tags=digest(clean[0].tags),
                    commands=digest(clean[0].commands), minus=digest(*clean[0]), plus=digest(*clean[1]),
                    noisy_minus=digest(*d.noisify(clean[0])), noisy_plus=digest(*d.noisify(clean[1]))))
        for arm in ARMS:
            for method in METHODS:
                base = results['redundant', arm, method]
                for layout in LAYOUTS[1:]:
                    b = results[layout, arm, method]
                    for metric in ('raw_lat', 'latent_lat', 'raw_ax', 'latent_ax', 'regret', 'raw_oblique', 'latent_oblique'):
                        effect = base[metric]-b[metric]
                        if metric.endswith('_ax') and layout == 'informative':
                            assert np.array_equal(base[metric], b[metric])
                        tables['effects'].append(dict(case=case, arm=arm, method=method,
                            subtracted=layout, metric=metric, **paired_stat(effect)))
        print('Checked', case, flush=True)
    inspect_half(d, tables['integration'])
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        with (out/(name+'.csv')).open('w', newline='') as h:
            writer = csv.DictWriter(h, fieldnames=rows[0].keys(), lineterminator='\n')
            writer.writeheader()
            for row in rows:
                writer.writerow({k: format(v, '.12g') if isinstance(v, (float, np.floating)) else v
                                 for k, v in row.items()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=RESULTS)
    run(parser.parse_args().out)
