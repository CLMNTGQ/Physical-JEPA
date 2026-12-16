"""Post hoc decomposition of physical retention and forecast error.

Rerun the same jobs, verify all old numbers, then substitute exact conditional
means at inference. The substitution uses the known law and is a diagnostic.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from fractions import Fraction

import numpy as np
import pandas as pd

from finite import F, H, MASS, HALF, ROOT, GRID, metrics, network, write_csv

R = Fraction(1, 2)
S = Fraction(9, 10)
NORM2 = (R**2+S**2)*(1+S**2)**2
THRESHOLD = 1-R**2/NORM2
L = H[:, None]*HALF/MASS
PERP = L-float(R)*F
NU = np.sqrt(float(NORM2-R**2))


def lower(alpha):
    return float(R)*alpha-NU*np.sqrt(max(0., alpha*(1-alpha)))


def proof_checks():
    assert NORM2 == Fraction(1736333, 500000)
    assert np.allclose(L@MASS, 0)
    assert np.allclose(L@(MASS*F), .5)
    assert np.allclose((L**2)@MASS, float(NORM2))
    # A different adverse rank-one target for each conditioning record.
    for a in [0., .5, float(THRESHOLD), .99, 1.]:
        w = np.sqrt(a)*F-np.sqrt(1-a)*PERP/NU
        assert np.allclose(w@MASS, 0)
        assert np.allclose(w**2@MASS, 1.)
        assert np.allclose((w@(MASS*F))**2, a)
        assert np.allclose(((w*L)@MASS)*(w@(MASS*F)), lower(a))
    assert abs(lower(float(THRESHOLD))) < 1e-12
    assert lower(.90) < 0 < lower(.95)


def measure(row, z, p, m):
    # Reuse the same population least-squares readout of F in both conditions.
    zc = z-MASS@z
    v = np.linalg.solve(zc.T@(MASS[:, None]*zc), zc.T@(MASS*F))
    a = row['share']
    gap = lambda forecasts: H*((forecasts[::2]-forecasts[1::2])@v)/2
    exact = gap(m)
    learned = gap(p)
    assert np.allclose(exact, L@(MASS*(zc@v)), atol=1e-9)
    assert exact.min() >= lower(a)-1e-8
    oracle = metrics(z, m, row['deficit'], 0.)['regret']
    if a > float(THRESHOLD):
        assert oracle == .0625
    return dict(**row, guaranteed=int(a > float(THRESHOLD)), bound=lower(a),
                exact_margin=exact.min(), learned_margin=learned.min(), exact_regret=oracle,
                fixes=int(((learned < -1e-10) & (exact > 1e-10)).sum()),
                harms=int(((learned > 1e-10) & (exact < -1e-10)).sum()))


def replay(job):
    return network(job, inspect_fit=measure)


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Run without -O')
    parser = argparse.ArgumentParser()
    parser.add_argument('--jobs', type=int, default=4)
    args = parser.parse_args()
    proof_checks()
    print('Uniform sufficient threshold', THRESHOLD, float(THRESHOLD), flush=True)
    jobs = [('cross', t, k, seed, 800) for t, k, seed in product(GRID, (1, 2, 8), range(5))]
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = list(pool.map(replay, jobs))
    ref = pd.read_csv(ROOT/'results'/'finite_mlp.csv')
    ref = ref[ref.method == 'cross'].drop(columns='method')
    data = pd.DataFrame(rows)
    np.testing.assert_allclose(data[ref.columns], ref, rtol=2e-8, atol=1e-9)
    print(data.assign(miss=data.regret > .0625, miss_exact=data.exact_regret > .0625).groupby(
        'k')[['guaranteed', 'miss', 'miss_exact', 'fixes', 'harms']].sum())
    write_csv('certificate.csv', rows)
