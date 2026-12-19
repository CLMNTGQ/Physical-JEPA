"""Post-pilot extension. Simultaneous prediction sets with bounded sensor errors."""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
from scipy.special import ndtri
from plant import Families, ARMS, MM, SIGMA, RESULTS, T, K, TAU, free, motion, forecast
from inverse import feasible, render_extremes
from assess import write


def intersect(s, radius):
    """Invert monotone observation bands including their flat portions."""
    low, high = s.z-radius, s.z+radius
    u = s.u[..., None]
    h = free(u,T)
    possible = (high >= motion(1.,s.u)) & (low <= motion(5.,s.u))
    def root(y):
        a = np.ones_like(y)
        b = np.broadcast_to(np.clip(h,1.,5.),y.shape)
        for _ in range(40):
            mid = (a+b)/2
            # Distance from free response to the capped one at a given gap.
            start = -TAU*np.log1p(-np.minimum(mid/u,1.-1.e-15))
            value = mid+(u-mid)*(-np.expm1(-(1+K)*np.maximum(0.,T-start)/TAU))/(1+K)
            left = value < y
            a,b = np.where(left,mid,a),np.where(left,b,mid)
        return (a+b)/2
    lower = np.where(low <= motion(1.,s.u),1.,root(low))
    upper = np.where(high >= motion(5.,s.u),5.,root(high))
    lo, hi = lower.max((-1,-2)), upper.min((-1,-2))
    bounds, witness, valid = feasible(lo,hi,allow_empty=True)
    valid &= possible.all((1,2,3,4)) & (lo<=hi+1.e-10).all((1,2))
    return bounds, witness, valid


def report():
    f = Families()
    tables = []
    for arm in ARMS:
        m = f.history(arm)
        radius = SIGMA*ndtri(1-.05/(2*m.z[0].size))
        gap, witness, ok = intersect(m,radius)
        fit = render_extremes(m,witness)
        residual = abs(fit-m.z[:,None]).max((1,2,3,4,5))
        assert np.all(residual[ok] <= radius+1.e-8)
        true = f.gap()
        covered = ok & (gap[:,0] <= true+1.e-9) & (gap[:,1] >= true-1.e-9)
        inside = np.max(np.abs(f.eps)*SIGMA,axis=(1,2,3,4)) <= radius
        assert np.all(covered[inside])
        yy = forecast(gap[ok])
        width = (yy[:,1]-yy[:,0])*MM
        tables.append(dict(layout=arm,n=f.n,band_mm=radius*MM,noise_inside=inside.sum(),
                           empty=(~ok).sum(),covered_including_empty_as_miss=covered.sum(),
                           mean_high_terminal_width_mm=width[:,-1,-1].mean(),
                           mean_worst_case_mse_mm2=np.mean(width**2)/4))
    return tables


if __name__ == '__main__':
    p = ArgumentParser()
    p.add_argument('--out',type=Path,default=RESULTS)
    cfg = p.parse_args()
    write(cfg.out,dict(bands=report()))
