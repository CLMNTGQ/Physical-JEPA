"""Development-only feasibility bound for two paths to one fixed physical pair."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from decoders import Checkpoint, choose
from finite import write_csv
from mechanics import simulate
from width_score import load
from width_train import DOMAINS, N


def pilot(d, n=512):
    # Row and column factors, including fixed target row and column (index 0).
    # In grasp these are centered components of compliance, in stance of log k/m.
    rng = np.random.default_rng(81520+DOMAINS.index(d))
    a, b = rng.uniform(-.5, .5, (2, n, 3))
    outer_a = a[:, :1]+b[:, 1:]
    outer_b = a[:, 1:]+b[:, :1]
    ref = a[:, 1:]+b[:, 1:]
    q = a[:, 0]+b[:, 0]
    assert np.allclose(outer_a+outer_b-ref, q[:, None])
    # Input marker changes have no physical effect. All six histories are disjoint.
    source = simulate(d, np.stack((outer_a, outer_b, ref), -1))[0].reshape(n, 2, 216)
    marker = rng.choice([-1., 1.], (n, 2, 3))
    x = np.concatenate((source, marker), -1)
    x = np.repeat(x[:, :, None], 2, axis=2)
    s = np.broadcast_to(np.array([-1., 1.]), x.shape[:-1])
    return np.concatenate((x, s[..., None]), -1).astype('float32'), q


def feasible(p0, p1, y):
    """No learned selector can improve on using the better candidate per world."""
    def loss(pred):
        return np.take_along_axis(y, pred.argmin(-1)[:, None], -1)[:, 0]-y.min(-1)
    a, b = p0.mean(1), p1.mean(1)
    l0, l1 = loss(a), loss(b)
    minimum = np.minimum(l0, l1).mean()
    margin = .05*abs(y[:, 0]-y[:, 1]).mean()/2
    vote = p0.argmin(-1)
    same = vote[:, 0] == vote[:, 1]
    wrong = same & (vote[:, 0] != y.argmin(-1))
    # Descriptive only. Retain the 80% deemed least risky by each score.
    # Use continuous gap disagreement even if both paths favor the same plan.
    def retain(metric):
        order = np.argsort(metric, kind='stable')
        return l0[order[:int(.8*len(order))]].mean()
    gaps = p0[..., 0]-p0[..., 1]
    path80 = retain(abs(gaps[:, 0]-gaps[:, 1]))
    margin80 = retain(-abs(gaps.mean(-1)))
    # A two-world control switches the hidden optimal action independently of all inputs.
    expected_hidden_error = .5*((vote != 0).astype(float)+(vote != 1))
    assert np.all(expected_hidden_error == .5)
    indist = same.mean()/2
    return dict(base=l0.mean(), refined=l1.mean(), average=loss((a+b)/2).mean(),
                path80=path80, margin80=margin80,
                oracle=minimum, candidate_gain=min(l0.mean(), l1.mean())-minimum,
                margin=margin, disagreement=1-same.mean(), both_wrong=wrong.mean(),
                hidden_agree_wrong=indist, action_change=(a.argmin(-1) != b.argmin(-1)).mean())


def main(path):
    torch.set_num_threads(1)
    rows = []
    for d in DOMAINS:
        x, q = pilot(d)
        xr, _, cr = load(path, d, 'v2_read')
        xd, _, cd = load(path, d, 'v2_dev')
        predictions = {}
        for tag in ('k1', 'k8', 'k32'):
            for j in range(N):
                model = Checkpoint(path, d, tag, j)
                readout = choose('rbf', model.deploy(xr)[0], cr, model.deploy(xd)[0], cd)
                predictions[tag, j] = [readout(z) for z in model.deploy(x)]
        _, y, _ = simulate(d, q)
        assert len(np.unique(y.argmin(-1))) == 2
        amb = simulate(d, np.array([-1., 1.]))[1]
        assert set(amb.argmin(-1)) == {0, 1}
        for (tag, seed), pair in predictions.items():
            rows.append(dict(domain=d, config=tag, seed=seed, **feasible(*pair, y)))
    write_csv('v2/paths.csv', rows)
    tab = pd.DataFrame(rows).groupby(['domain', 'config']).mean().drop(columns='seed')
    # Pool paired seeds before selecting a static method, allowing the same method for all seeds.
    tab['best_static_gain'] = tab[['base','refined','average']].min(axis=1)-tab.oracle
    print(tab.round(7).to_string())


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--cache', type=Path, required=True)
    main(p.parse_args().cache)
