"""Analytic control, matched histories and numerical feasibility. No neural fits."""
import numpy as np
import pandas as pd
from benchmark import (Families, DOMAINS, reference, embed, decode, inverse, resolve,
                       render, contrasts, costs, regret, NOISE, RESULT)


def scalar():
    rows = []
    rng = np.random.default_rng(202601)
    v, n = 1., 300000
    q, e, f, a, b, t = rng.normal(size=(6, n))
    for s, m, irreducible in [(0., .4, .2), (.5, .4, .2), (.5, 0., 0.)]:
        for rho in [0., 1/3, 1.]:
            x = np.stack((q+s*e+m*a, q+s*(rho*e+np.sqrt(1-rho*rho)*f)+m*b))
            y = q+irreducible*t
            c = ((1+rho)*s*s+m*m)/2
            exact = irreducible**2+v*c/(v+c)
            cov = np.full((2, 2), v+rho*s*s)
            np.fill_diagonal(cov, v+s*s+m*m)
            weights = np.array([v, v])@np.linalg.pinv(cov)
            np.testing.assert_allclose(v+irreducible**2-v*weights.sum(), exact, atol=1e-14)
            loss = (y-weights@x)**2
            se = loss.std(ddof=1)/np.sqrt(n)
            assert abs(loss.mean()-exact) < 5*se
            rows.append(dict(s=s, noise=m, target=irreducible, rho=rho, n=n,
                             theory=exact, empirical=loss.mean(), se=se))
    return rows


def mse(a):
    return np.mean(a*a, axis=(-2, -1))


def pilot(d):
    ref = reference(d)
    f = Families(d, 1024, 202701+DOMAINS.index(d))
    g = f.goals()
    rows, diffs, twins = [], [], []
    for amp in (0., .5, 1.):
        y = f.target(amp)
        z = embed(y, ref)
        c = costs(y, g)
        upper = regret(c, costs(decode(z, ref), g).argmin(-1))
        twin = [f.target(amp, hidden=np.full(f.n, sign)) for sign in (-1, 1)]
        tp, tm = [costs(t, g) for t in twin]
        pair = (tp+tm)/2
        floor = pair.min(-1)-(tp.min(-1)+tm.min(-1))/2
        df = contrasts(embed(twin[0]-twin[1]+ref['mu'], ref))
        twins.append(dict(domain=d, amplitude=amp, n=f.n,
                          switches=np.mean(tp.argmin(1) != tm.argmin(1)),
                          contrast_floor=mse(df).mean()/4, regret_floor=floor.mean(),
                          exact_embedding_regret=upper.mean(),
                          half_step_rmse=np.sqrt(mse(y-f.target(amp, substeps=2)).mean())))
        for noise in (0., NOISE):
            e = {}
            for key, x, eq in f.evidence(3, amp, noise*ref['unit'],
                                         ('repeat', 'distinct', 'copy')):
                # Each path supplies a physical prediction. Average their parameters.
                theta = resolve(d, inverse(d, x)).mean(1)
                pred = render(d, theta)
                p = embed(pred, ref)
                loss = mse(contrasts(p-z))
                reg = regret(c, costs(pred, g).argmin(1))
                # Fixed same-input alternative checks for room to improve on direct inversion.
                simple = mse(contrasts(.85*p-z))
                rows.append(dict(domain=d, amplitude=amp, noise=noise, history=key, n=f.n,
                                 contrast_mse=loss.mean(), mse_shrunk=simple.mean(),
                                 regret=reg.mean(), raw_mse=mse(y-pred).mean()))
                e[key] = loss, reg, simple
            for name, a, b in [('repeat_minus_distinct', 'repeat', 'distinct'),
                               ('copy_minus_repeat', 'copy', 'repeat')]:
                for j, metric in enumerate(('contrast_mse', 'regret', 'mse_shrunk')):
                    x = e[a][j]-e[b][j]
                    se = x.std(ddof=1)/np.sqrt(f.n)
                    diffs.append(dict(domain=d, amplitude=amp, noise=noise, comparison=name,
                                      metric=metric, n=f.n, mean=x.mean(), se=se,
                                      low=x.mean()-1.96*se, high=x.mean()+1.96*se))
    return rows, diffs, twins


if __name__ == '__main__':
    RESULT.mkdir(exist_ok=True, parents=True)
    records = {'scalar': scalar(), 'pilot': [], 'pilot_pairs': [], 'twins': []}
    for domain in DOMAINS:
        for label, rows in zip(('pilot', 'pilot_pairs', 'twins'), pilot(domain)):
            records[label].extend(rows)
        print(domain, 'pilot complete', flush=True)
    for name, data in records.items():
        pd.DataFrame(data).to_csv(RESULT/(name+'.csv'), index=False, float_format='%.10g')
