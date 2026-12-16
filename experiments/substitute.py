"""Post hoc oracle for reduced mechanics. Privileged and never used to act.

Use the simulated target response and integrate over its three future signs.
All encoder weights are frozen. Sign probabilities are exact. Networks use
float32 as in the original experiment. The simulator conditions on the entire
generated support, before numerical rounding of the 220 predictor inputs.
"""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from evaluate import predict, regret, RESULTS
from finite import write_csv
from learn import mlp, ridge, standard, NSEED, NREAD
from records import support, outcomes, PLANS


@torch.no_grad()
def integrate(model, state, x, obs, norm):
    """E[z(future) | simulated support, command], with the original latent scale."""
    signals = torch.tensor(obs[..., :36])
    signals = (signals-state['ym'])/state['ys']
    mu, sd = norm
    signs = torch.tensor(x[..., -4:-1])
    signs[..., 0] *= torch.tensor(x[..., -1])
    total = np.zeros(obs.shape[:-1]+(1,))
    summed = 0.
    for e in product((-1., 1.), repeat=3):
        mass = np.prod([.95 if sign == 1 else .05 for sign in e])
        cue = (signs*torch.tensor(e)-mu)/sd
        y = torch.cat((signals, cue), dim=-1)
        z = (model(y)-state['latent_mu'])/state['latent_sd']
        total += mass*z.numpy().astype(float)
        summed += mass
    assert np.isclose(summed, 1.) and np.isfinite(total).all()
    return total


def run(cache):
    torch.set_num_threads(1)
    sizes = pd.read_csv(RESULTS/'groups_test.csv').set_index('domain').n
    original = pd.read_csv(RESULTS/'mechanics_test.csv').set_index(['domain', 'method', 'seed'])
    rows, path = [], []
    for d in PLANS:
        with np.load(cache/(d+'.npz')) as f:
            norm = standard(torch.as_tensor(f['obs'][..., 36:]), .03)
            read = f['read']
            rc = f['rc']
        n = int(sizes[d])
        x = support(d, 'test', n).features
        methods = ('cross', 'predict')
        frozen = {(m, seed): predict(cache, d, m, seed, x)
                  for m in methods for seed in range(NSEED)}
        # The following operations have privileged simulator access.
        ro, rc2, _ = outcomes(d, 'read', NREAD)
        assert np.array_equal(rc, rc2)
        obs, costs, _ = outcomes(d, 'test', n)
        best = costs.argmin(-1)[:, None]
        for (m, seed), (pred, _, _, _, _, extra) in frozen.items():
            state = torch.load(cache/f'{d}-{m}-{seed}.pt', map_location='cpu', weights_only=True)
            encoder = mlp(39, 1)
            encoder.load_state_dict(state['target'])
            encoder.eval()
            read_mean = integrate(encoder, state, read, ro, norm)
            mean = integrate(encoder, state, x, obs, norm)
            w, b = state['heads'][0]
            w = w.numpy()
            assert np.allclose(pred, extra['z']*w.item()+b)
            fixed = mean@w+b
            # Additional control for shifts in scale. Only the original readout split is used.
            v, a = ridge(read_mean, rc)
            refit = mean@v+a
            base = regret(pred, costs).mean()
            assert abs(base-original.loc[d, m, seed].regret) < 1e-8
            ok = pred.argmin(-1) == best
            after = fixed.argmin(-1) == best
            gap = np.abs(costs[..., 0]-costs[..., 1])[:, None]
            saved = np.mean(gap*(~ok & after))
            lost = np.mean(gap*(ok & ~after))
            exact = regret(fixed, costs).mean()
            assert np.isclose(base-exact, saved-lost)
            for weight in np.linspace(0, 1, 21):
                latent = (1-weight)*extra['z']+weight*mean[..., 0]
                dist = ((latent-mean[..., 0])**2).mean()
                assert np.isclose(dist, (1-weight)**2*((extra['z']-mean[..., 0])**2).mean())
                current = regret(latent*w.item()+b, costs).mean()
                if weight == 0:
                    assert np.isclose(current, base)
                if weight == 1:
                    assert np.isclose(current, exact)
                path.append(dict(domain=d, method=m, seed=seed, weight=weight, mse=dist,
                                 regret=current, change=current-base))
            rows.append(dict(domain=d, method=m, seed=seed, regret=base, exact=exact,
                             refit=regret(refit, costs).mean(), sign_changed=int(w.item()*v.item() < 0),
                             fixed_fraction=(~ok & after).mean(), broken_fraction=(ok & ~after).mean(),
                             saved=saved, lost=lost, forecast_mse=((mean[..., 0]-extra['z'])**2).mean()))
        print(d, 'frozen scores verified and target signs integrated', flush=True)
    write_csv('substitution.csv', rows)
    write_csv('interpolation.csv', path)
    print(pd.DataFrame(rows).groupby(['domain','method']).mean().round(6).to_string())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache', type=Path, default=Path('.physical-jepa-cache'))
    run(parser.parse_args().cache)
