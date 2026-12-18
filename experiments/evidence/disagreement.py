"""Supplementary Gaussian calculation. No fitted models or evaluation families."""
import numpy as np
import pandas as pd
from benchmark import RESULT


def compute(n=400000, seed=715044):
    rng = np.random.default_rng(seed)
    q, t, u, v, a, b = rng.normal(size=(6, n))
    pi, s, m, target = .5, .5, .4, .2
    c = (rng.random(n) < pi).astype(float)
    rows = []
    for rho in [0., 1/3, 1.]:
        x1 = q + c*s*u + m*a
        x2 = q + c*s*(rho*u+np.sqrt(1-rho*rho)*v) + m*b
        y = q+target*t
        z = (x1-x2)**2
        e = (y-(x1+x2)/2)**2
        theory = pi*(1-pi)*(1-rho*rho)*s**4
        var0, var1 = 2*m*m, 2*(m*m+(1-rho)*s*s)
        var_z = 3*((1-pi)*var0**2+pi*var1**2)-((1-pi)*var0+pi*var1)**2
        slope = theory/var_z
        product = (z-z.mean())*(e-e.mean())
        se = product.std(ddof=1)/np.sqrt(n)
        assert abs(product.mean()-theory) < 5*se
        mean_e = target**2 + m**2/2 + pi*(1+rho)*s*s/2
        pred = mean_e+slope*(z-((1-pi)*var0+pi*var1))
        improvement = (e-mean_e)**2-(e-pred)**2
        gain = theory**2/var_z
        assert abs(improvement.mean()-gain) <= 5*improvement.std(ddof=1)/np.sqrt(n)
        rows.append(dict(rho=rho, n=n, analytic_covariance=theory,
                         simulated_covariance=product.mean(), se=se,
                         affine_gain=gain, simulated_gain=improvement.mean()))
    return pd.DataFrame(rows)


if __name__ == '__main__':
    data = compute()
    data.to_csv(RESULT/'disagreement.csv', index=False, float_format='%.10g')
    print(data.to_string(index=False))
