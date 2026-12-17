"""Independent algebra and scoring arithmetic, reusing inputs and frozen forecasts.

Run after score.py and pairs.py. A same-machine check cannot supply external review.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from worlds import families, DOMAINS
from pairs import twins

SCORES = Path(__file__).resolve().parents[2]/'results/composition'


def summary(deltas, tail=.0125):
    """Match the locked resampling stream using counts as bootstrap weights."""
    gen = np.random.default_rng(85531)
    ns, n = deltas.shape
    values = []
    for _ in range(100):
        ii = gen.integers(ns, size=(100, ns))
        jj = gen.integers(n, size=(100, n))
        a = np.array([np.bincount(j, minlength=ns) for j in ii])
        b = np.array([np.bincount(j, minlength=n) for j in jj])
        values.extend(np.einsum('bi,ij,bj->b', a, deltas, b, optimize=True)/(n*ns))
    return np.array([deltas.mean(), *np.quantile(values, [tail,1-tail])])


def close(x, y):
    np.testing.assert_allclose(x, y, atol=1e-10, rtol=1e-7)


def algebra():
    rng = np.random.default_rng(567)
    # Arbitrary noncommuting factors, change of basis and a disconnected cut.
    b, e = np.eye(2)+rng.normal(size=(2, 4, 2, 2))*.25
    g = e[None] @ b[:, None]
    s = np.array([[1., .3],[-.2, 1.]])
    close((e@np.linalg.inv(s))[None]@(s@b)[:, None], g)
    q = g[0, 0]
    for r in range(1, 4):
        q = g[r,r]@np.linalg.inv(g[r,r-1])@q
        close(q, g[0,r])
    # Different latent bases on either side leave six observed edges unchanged.
    b[0] = s@b[0]
    e[0] = e[0]@np.linalg.inv(s)
    alt = e[None]@b[:, None]
    close(alt[0,0], g[0,0])
    close(alt[1:,1:], g[1:,1:])
    assert np.linalg.norm(alt[0,3]-g[0,3]) > .01
    # In a two-world ambiguity the mean is an optimal blind predictor.
    z = rng.normal(size=(2, 200, 8, 2))
    p = rng.normal(size=z.shape[1:])
    close(((p-z)**2).mean(), ((p-z.mean(0))**2).mean()+((z[1]-z[0])**2).mean()/4)


def check(folder, d, k):
    stat = pd.read_csv(SCORES/'test_scores.csv').query('domain==@d')
    pairs = pd.read_csv(SCORES/'test_pairs.csv').query('domain==@d')
    compare = pd.read_csv(SCORES/'test_comparisons.csv').query('domain==@d and primary==1').iloc[0]
    margin = pd.read_csv(SCORES/f'test_margin_{d}.csv').iloc[0]
    with np.load(folder/f'{d}-train.npz') as data:
        w, mu = data['w'], data['mu']
    _, goal, reveal, _ = families(d, 1024, 79550+k)
    y = reveal()
    z = np.einsum('nai,ij->naj', y-mu, w)
    physical = np.sum((y-goal[:,None])**2, axis=-1)/16
    mses = {}
    for edges in (3, 5, 7):
        with np.load(folder/f'{d}-test-{edges}.npz') as raw:
            for row in stat[stat.edges==edges].itertuples():
                p = raw[f'{row.method}_{row.seed}']
                err = np.sum((p-z)**2, axis=(1, 2))/16
                close(err.mean(), row.mse)
                distance = (p+(mu[None]-goal[:, None])@w)**2
                ix = np.argmin(distance.sum(2), axis=1)
                r = np.take_along_axis(physical, ix[:,None], axis=1).ravel()-physical.min(1)
                close(r.mean(), row.regret)
                if edges == 7:
                    mses.setdefault(row.method, []).append(err)
    c, m = np.stack(mses[compare.reference]), np.stack(mses['matrix'])
    for row, diff in ((compare, c-m), (margin, .95*c-m)):
        close(summary(diff), [row['mean'],row.lo975,row.hi975])
    h, g, twins_y = twins(d, 768, 79660+k)
    assert np.array_equal(np.any(h[0] != h[1], axis=(0, 2)), [False, True, False, False, False, False, False])
    yy = twins_y()
    df = (yy[1]-yy[0])@w
    opt = ((yy-g[None, :, None])**2).sum(-1).argmin(-1)
    change = opt[0] != opt[1]
    with np.load(folder/f'{d}-test-pairs.npz') as raw:
        for row in pairs.itertuples():
            p = raw[f'{row.method}_{row.seed}']
            close(np.sum((p[1]-p[0]-df)**2)/np.sum(df**2), row.relative_error)
            pick = ((p+(mu[None]-g[:,None])@w)**2).sum(-1).argmin(-1)
            close(np.mean((pick[:,change] == opt[:,change]).all(0)), row.both_correct_on_switch)
            assert change.sum()==row.switch_n
    more = pd.read_csv(SCORES/'relocation.csv').query('domain==@d and primary==1')
    assert len(more) == 2
    with np.load(folder/f'{d}-relocation.npz') as data:
        for row in more.itertuples():
            gaps = data['bound_'+row.metric]-np.max(data['matrix_'+row.metric], axis=1)
            close(summary(gaps, .00625), [row.gap, row.lo9875, row.hi9875])
    print(d, 'checked both relocation intervals.')
    print(d, 'verified', len(stat), 'forecasts,', len(pairs), 'intervention rows and both intervals')


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--cache', type=Path, required=True)
    opt = cli.parse_args()
    algebra()
    for i, d in enumerate(DOMAINS):
        check(opt.cache, d, i)
