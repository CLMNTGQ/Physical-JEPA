"""Independent checks for the contact protocol. Does not fit a model."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.special import expit
import torch
from contact_data import (Contact, N, SEEDS, EVAL_SEED, PROBS, QUERIES, TAUS, RESULTS,
                          fixed, embed)
from learn import MODES, load, draw
from residual import estimates
from metrics import energy
from action_pilot import posterior_fraction


def scalar(f, sub, tau=None, pulse=False):
    """The scalar displacement is collinear with the generalized drive."""
    norm = np.hypot(f[..., 0], f[..., 1])
    v = np.zeros_like(norm)
    x = v.copy()
    dt = .01/sub
    record = []
    for k in range(8):
        for j in range(1, 10*sub+1):
            t = k*.1+j*dt
            scale = (.85-.5*np.cos((2*k+1)*np.pi/8)) if pulse else 1.
            if tau is not None:
                scale = np.minimum(1., t/tau)
            v = v + dt*(norm*scale-.75*v-.4*v**2)
            x = x + dt*v
        record.append(x.copy())
    return (np.stack(record, axis=-1)[..., None]*f[..., None, :]/norm[..., None, None]).reshape(
        *norm.shape, 16)


def physics_checks():
    gap = 0.
    for sub in (1, 2):
        test = Contact(N, EVAL_SEED, sub)
        for h in (0, 1):
            mem = test.support(h, False)
            drive = test.u @ test.g.swapaxes(-1, -2)
            tau = np.full(drive.shape[:-1], 1.e-6)
            tau[:, :2, 0, 1] = np.where(test.u[:, :2, 0, 1, 1] == 1, TAUS[h], 1.e-6)
            tau[:, 2, 0, 1] = TAUS[1-h]
            alt = scalar(drive, sub, tau=tau)[test.order]
            gap = max(gap, np.max(np.abs(alt-mem.positions)))
        target = test.targets()
        for r in (0, 1):
            u = np.broadcast_to(QUERIES, (N, 8, 2)).copy()
            u[..., 1] *= test.factor[:, r, None]
            alt = scalar(u @ test.query.transpose(0, 2, 1), sub, pulse=True)
            gap = max(gap, np.max(np.abs(alt-target[:, r])))
    assert gap < 1.e-13
    print('max scalar vs vector coordinate error', gap)


def analytic_checks():
    # Integrate directly over a unit normal conditional on H=C, including
    # harder synthetic separations for which the posterior is not saturated.
    ds = np.array([0., .2, .5, 1., 2., 4., 7., 10., 14., 20., 60.])
    worst = 0.
    for q in PROBS:
        for d, e in zip(ds, posterior_fraction(ds)):
            def integrand(z):
                p = (1.-q)+(2*q-1.)*expit(d*z+.5*d*d)
                return 4*p*(1-p)*np.exp(-.5*z*z)/np.sqrt(2*np.pi)
            left = quad(integrand, -14., 14., epsabs=1.e-14)[0]
            right = 4*q*(1-q)+(2*q-1.)**2*e
            worst = max(abs(left-right), worst)
    assert worst < 2.e-13
    print('max independent posterior integration error', worst)


def expected_mse(pred, targets, h, q):
    """Variance plus error to the mean, independent of enumerated cell scores."""
    pc = q if h == 1 else 1.-q
    a, c = targets[:, 0], targets[:, 1]
    expected = a*(1-pc)+c*pc
    return np.mean((pred-expected)**2+pc*(1-pc)*(c-a)**2)


def energy_check(z, targets):
    """Explicit pair summation for the first two families and both outcomes."""
    z, targets = z[:2], targets[:2]
    all_w = np.full(z.shape[:2], 1./32)
    result = energy(z, all_w, targets)
    def dist(a, b):
        d = a-b
        return np.sqrt(np.mean((d[1:]-d[:1])**2))
    for k, cloud in enumerate(z):
        diversity = 0.
        for i in range(32):
            for j in range(i):
                scale = 16*15 if i//16 == j//16 else 16*16
                diversity += .25*dist(cloud[i], cloud[j])/scale
        for r, y in enumerate(targets[k]):
            v = np.mean([dist(y, z0) for z0 in cloud])-diversity
            assert abs(result[k, r]-v) < 1.e-12


def score_checks(out, cache):
    tab = pd.read_csv(out/'fits.csv')
    slopes = pd.read_csv(out/'training.csv')
    assert len(tab) == 75
    assert (slopes.groupby('seed').targets.nunique() == 1).all()
    f = Contact(N, EVAL_SEED)
    y = f.targets()
    z = embed(y, fixed())
    d0 = np.mean((y[:, 1]-y[:, 0])**2)/4
    np.testing.assert_allclose(d0, pd.read_csv(out/'bounds.csv').D_raw.iloc[0], rtol=1.e-10)
    support = [f.support(h) for h in (0, 1)]
    candidates = [estimates(m) for m in support]
    values = {}
    for model in ('graph', 'residual', *MODES):
        for seed in SEEDS:
            if model in MODES:
                net = load(cache, model, seed, .75)
                samples = [draw(net, model, m, seed) for m in support]
                if seed == SEEDS[0]:
                    energy_check(samples[0][1], z)
                means = [(raw.mean(1), lat.mean(1)) for raw, lat in samples]
            else:
                beta = (slopes[(slopes.seed == seed)&(slopes.train_q == .75)].slope.iloc[0]
                        if model == 'residual' else 0.)
                means = []
                for pred, w in candidates:
                    p = (.5+beta*(w-.5))[:, None, None]
                    raw = pred[:, 0]+p*(pred[:, 1]-pred[:, 0])
                    means.append((raw, embed(raw, fixed())))
            for q in PROBS:
                row = tab[(tab.method == model)&(tab.seed == seed)&
                          (tab.train_q == .75)&(tab.eval_q == q)].iloc[0]
                for i, t in enumerate((y, z)):
                    check = np.mean([expected_mse(m[i], t, h, q) for h, m in enumerate(means)])
                    np.testing.assert_allclose(check, row[['raw', 'latent'][i]], rtol=2.e-10)
                values[model, seed, q] = row.raw
    print('checked 90 raw/latent MSE values and independent energy sums')
    for seed in SEEDS:
        assert values['graph', seed, .75]-values['residual', seed, .75] > .05*d0
    effects = pd.read_csv(out/'effects.csv')
    primary = effects[effects.q == .75]
    upper = primary[primary.effect == 'excess'].high.max()
    lower = primary[primary.effect == 'cue_gain'].low.min()
    neutral = tab[(tab.method == 'residual')&(tab.train_q == .5)].mass_rmse.max()
    print('min gain lower limit', lower, 'max excess upper limit', upper, 'worst null RMSE', neutral)
    assert lower > .05 and upper < .05 and neutral < .05


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    arg = argparse.ArgumentParser()
    arg.add_argument('--cache', type=Path, required=True)
    arg.add_argument('--out', type=Path, default=RESULTS)
    arg.add_argument('--ref', type=Path)
    opt = arg.parse_args()
    torch.set_num_threads(1)
    if opt.ref:
        with np.load(opt.ref) as old:
            for k in ('w', 'mu', 'unit', 'scale', 'decoder'):
                np.testing.assert_array_equal(old[k], fixed()[k])
    physics_checks()
    analytic_checks()
    score_checks(opt.out, opt.cache)
