"""Frozen support-only inference, then scoring, selection or paired bootstrap."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from finite import ROOT, write_csv
from scipy.special import expit
from learn import METHODS, NSEED, NDEV, Pooled, mlp, features, cost_forecast
from records import support, outcomes, new_menu, observer, PLANS, simulate

# Fixed candidates for the primary test. Masking enjoys extra knowledge of
# channel identity. The physical observer uses known dynamics. Report both separately.
ELIGIBLE = ('predict', 'paired', 'average', 'within', 'inverse', 'fork',
            'align_inv', 'fork_align_inv', 'pool', 'direct', 'pool_direct', 'gap', 'trace')
RESULTS = ROOT/'results'


def predict(path, domain, method, seed, xs):
    ck = torch.load(path/f'{domain}-{method}-{seed}.pt', weights_only=True, map_location='cpu')
    model = Pooled() if method in ('pool', 'pool_direct') else mlp(220, 36 if method == 'trace' else 1)
    model.load_state_dict(ck['model'])
    model.eval()
    heads = [(w.numpy(), b) for w, b in ck['heads']]
    z = features(model, ck, xs, method)
    znew = features(model, ck, new_menu(xs, domain), method)
    pred, fresh = [cost_forecast(feat, ck, method, domain, heads[0]) for feat in (z, znew)]
    peak = np.stack([z@w+b for w, b in heads[1:]], -1)
    assert all(np.isfinite(v).all() for v in (pred, fresh, peak))
    extra = {}
    if 'target' in ck:
        w, b = ck['quadratic']
        extra.update(z=z[..., 0], prob=expit(ck['beta']*(pred[..., 0]-pred[..., 1])),
                     quadratic=np.concatenate([z, z**2], axis=-1)@w.numpy()+b)
    return pred, fresh, peak, ck['train_params'], ck['deploy_params'], extra


def prediction_error(path, domain, method, seed, obs, z):
    # Used on development groups only. Feature scaling from training only.
    ck = torch.load(path/f'{domain}-{method}-{seed}.pt', weights_only=True, map_location='cpu')
    y = torch.tensor(obs)
    y[..., :36] = (y[..., :36]-ck['ym'])/ck['ys']
    with np.load(path/f'{domain}.npz') as data:
        cues = torch.as_tensor(data['obs'][..., 36:]).reshape(-1, 3)
    y[..., 36:] = (y[..., 36:]-cues.mean(0))/cues.std(0, unbiased=False).clamp(min=.03)
    if method == 'clean':
        y[..., -3:] = 0
    teacher = mlp(39, 1)
    teacher.load_state_dict(ck['target'])
    with torch.no_grad():
        encoded = ((teacher(y)-ck['latent_mu'])/ck['latent_sd']).numpy()[..., 0]
    return np.mean((encoded-z)**2)



def regret(pred, costs):
    ix = pred.argmin(-1)
    chosen = np.take_along_axis(costs[:, None], ix[..., None], axis=3)[..., 0]
    return (chosen-costs.min(-1)[:, None]).mean((1, 2))


def score(domain, split, path, n):
    torch.set_num_threads(1)
    inputs = support(domain, split, n)
    # No held-out targets, costs, physical parameters, new observations or updates.
    pred = {(m, seed): predict(path, domain, m, seed, inputs.features)
            for m in METHODS for seed in range(NSEED)}
    analytic = observer(domain, inputs.trace)
    digest = hashlib.sha256()
    for parts in pred.values():
        for values in parts[:3]:
            digest.update(values.astype('<f8').tobytes())
    print(domain, split, 'locked predictions', digest.hexdigest(), flush=True)
    obs, cost, peaks = outcomes(domain, split, n)
    _, novel, _ = outcomes(domain, split, n, new=True)
    best = cost.argmin(-1)
    rev = best[:, 0] != best[:, 1]
    assert rev.any() and (~rev).any()
    # Alternative held-out worlds with identical support and an unobserved
    # pair-specific change of the response. The two optima must be opposite.
    amb = simulate(domain, np.array([-1., 1.]))[1]
    assert set(amb.argmin(1)) == {0, 1}
    status = dict(domain=domain, n=n, reversals=int(rev.sum()),
                  observer=regret(analytic, cost).mean(),
                  blind_A=(cost[..., 0]-cost.min(-1)).mean(),
                  blind_B=(cost[..., 1]-cost.min(-1)).mean(),
                  random=abs(cost[..., 0]-cost[..., 1]).mean()/2,
                  ambiguous_floor=amb.mean(0).min()-amb.min(1).mean(),
                  prediction_sha256=digest.hexdigest())
    rows, risks, diagnostics = [], {}, []
    for (m, seed), (p, pn, peak, nt, nd, extra) in pred.items():
        r = regret(p, cost)
        choice = p.argmin(-1)
        correct = choice == best[:, None]
        flipped = choice[..., 0] != choice[..., 1]
        nuisance = choice[:, 0] != choice[:, 1]
        observed_gap = p[..., 0]-p[..., 1]
        true_gap = cost[:, None, :, 0]-cost[:, None, :, 1]
        risks.setdefault(m, []).append(r)
        # Expected cost across equally likely indistinguishable alternatives.
        amb_r = amb.mean(0)[choice].mean()-amb.min(1).mean()
        peak_rmse = np.sqrt(((peak-peaks[:, None, :, :, None])**2).mean((0, 1, 2, 3)))
        if extra:
            z, prob = extra['z'], extra['prob']
            gz = (z[..., 0]-z[..., 1])/2
            D = gz[..., 0]-gz[..., 1]
            agreement = (D[:, 0]*D[:, 1]).mean()/(2*(gz**2).mean()+1e-12)
            min_gap = np.min(abs(true_gap[:, 0]), axis=1)
            lower = ((~flipped)*(rev*min_gap/2)[:, None]).mean()
            assert lower <= r.mean()+1e-10
            diagnostic = dict(domain=domain, method=m, seed=seed, regret=r.mean(),
                              wrong=1-correct.mean(), quadratic=regret(extra['quadratic'], cost).mean(),
                              switch_floor=lower, brier=np.mean((prob-best[:, None])**2),
                              hidden_brier=.25+np.mean((prob-.5)**2))
            if split == 'dev':
                diagnostic.update(agreement=agreement, pred_mse=prediction_error(
                    path, domain, m, seed, obs, z))
            diagnostics.append(diagnostic)
        rows.append(dict(domain=domain, method=m, seed=seed, regret=r.mean(),
                         correct=correct.mean(), both_on_reversal=correct[rev].all(-1).mean(),
                         false_switch=flipped[~rev].mean(), nuisance_flip=nuisance.mean(),
                         gap_rmse=np.sqrt(((observed_gap-true_gap)**2).mean()),
                         unseen3=regret(pn, novel).mean(), peak16=peak_rmse[0],
                         peak64=peak_rmse[1], ambiguous=amb_r, train_params=nt, predictor_params=nd))
    return status, rows, diagnostics, {k: np.stack(v) for k, v in risks.items()}


def choose(status, risks):
    other = min(ELIGIBLE, key=lambda x: risks[x].mean())
    diff = risks[other]-risks['cross']
    margin = status['random']*.05
    # Planning approximation for variation from groups only, capped pilot.
    raw = int(np.ceil((2.242*diff.mean(0).std(ddof=1)/margin)**2))
    n = min(1024, max(256, raw))
    return dict(domain=status['domain'], comparator=other, margin=margin,
                n_groups_only=raw, n_locked=n)


def interval(delta):
    """Same sampled group indices across initializations, same initializations across groups."""
    rng = np.random.default_rng(90710)
    r, n = delta.shape
    draws = []
    for _ in range(100):
        s = rng.integers(r, size=(100, r))
        g = rng.integers(n, size=(100, n))
        draws.append(np.take_along_axis(delta[s].mean(1), g, axis=1).mean(1))
    ll, lo, hi, hh = np.quantile(np.concatenate(draws), [.0125, .025, .975, .9875])
    return dict(diff=delta.mean(), lo95=lo, hi95=hi, lo975=ll, hi975=hh)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--split', choices=['dev', 'test'], required=True)
    args = parser.parse_args()
    dev = args.split == 'dev'
    if not dev:
        fixed = pd.read_csv(RESULTS/'selection.csv').set_index('domain')
    settings, metadata, table, effects, diag = [], [], [], [], []
    for d in PLANS:
        n = NDEV if dev else int(fixed.loc[d, 'n_locked'])
        status, rows, diagnostics, data = score(d, args.split, args.cache, n)
        metadata.append(status)
        table.extend(rows)
        diag.extend(diagnostics)
        if dev:
            settings.append(choose(status, data))
        else:
            ref = fixed.loc[d, 'comparator']
            diff = data[ref]-data['cross']
            margin = float(fixed.loc[d, 'margin'])
            result = interval(diff)
            effects.append(dict(domain=d, comparator=ref, margin=margin,
                                passed=int(result['lo975'] > margin), **result))
            write_csv('paired_'+d+'.csv', [dict(group=j, **{'seed'+str(i): val for i, val in enumerate(row)})
                                             for j, row in enumerate(diff.T)])
    write_csv('mechanics_'+args.split+'.csv', table)
    write_csv('readout_'+args.split+'.csv', diag)
    write_csv('groups_'+args.split+'.csv', metadata)
    write_csv('selection.csv' if dev else 'effects.csv', settings if dev else effects)
    print(pd.DataFrame(settings if dev else effects).to_string(index=False))
    print(pd.DataFrame(table).groupby(['domain', 'method']).regret.mean().unstack().T.round(6))


if __name__ == '__main__':
    main()
