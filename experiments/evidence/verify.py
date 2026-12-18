"""Independent computations for the evidence study. No parameter updates here."""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import pdist
from benchmark import DOMAINS, RESULT, Families, route, NOISE, render
from evidence_net import load_net, normalize, tensor, MODES
from evidence_score import trials, randoms, particles, S
from physics import simulate_fast


def checks(d, path):
    f, eps = randoms(d, 'test', 7)
    with np.load(path/f'{d}-ref.npz') as data:
        ref = dict(data)
    for length in (3, 5, 7):
        routes = [set(zip(*route(length, *t))) for t in ((), (True,), (True, 1))]
        assert all(len(k) == length and (0, 0) not in k for k in routes)
        assert not routes[0].intersection(routes[1])
        assert len(routes[0].intersection(routes[2])) == 1
    mock = Families(d, 64, 640018)
    before = list(mock.evidence(7, 1, NOISE*ref['unit']))
    y = mock.target(1)
    mock.hidden *= -1
    assert np.min(np.linalg.norm(mock.target(1)-y, axis=(1, 2))) > 0
    for (_, a, _), (_, b, _) in zip(before, mock.evidence(7, 1, NOISE*ref['unit'])):
        np.testing.assert_array_equal(a, b)
    p = mock.theta(0, 0)
    err = np.max(abs(simulate_fast(d, p)-render(d, p)))
    assert err < .00015

    net = load_net(path, d, 'adaptive', 2, 0)
    # Duplicating the same route must equal a single source of randomness.
    _, raw, eq = before[-1]
    x = normalize(raw, ref)
    a = particles(net, x, eq, eps[:64])
    other = eps[:64].copy()
    other[:, :, 1] = other[:, :, 0]
    b = particles(net, x, eq, other)
    np.testing.assert_array_equal(a, b)
    with torch.no_grad():
        noise = tensor(other[:, :, 0])
        src = torch.cat((tensor(x[:, 0]), torch.ones(64, 7, 1)), -1)
        m, u, v = net.encode(src).chunk(3, -1)
        g = (.05+2.95*torch.sigmoid(net.gate(tensor([[0., 1.]]))-.75)).item()
        chart = m[:, None]+.25*g*(u[:, None]*noise[..., :1]+v[:, None]*noise[..., 1:])
        q = net.reduce(chart).reshape(64, S, 4)
        head = torch.cat((q[:, :, None].expand(-1, -1, 8, -1),
                          net.action.expand(64, S, -1, -1)), -1)
        np.testing.assert_allclose(a, net.head(head).numpy(), atol=2e-5, rtol=2e-5)

    i = trials('test').index((7, 1, 'partial'))
    _, raw, eq = next(f.evidence(7, 1, NOISE*ref['unit'], ('partial',)))
    x = normalize(raw, ref)
    z = particles(net, x, eq, eps)
    # Swap the effective noise, preserving the shared draw at the common pair.
    reversed_eps = eps[:, :, ::-1].copy()
    reversed_eps[:, :, 0, :, 0] = np.where(eq[:, None], eps[:, :, 0, :, 0],
                                            eps[:, :, 1, :, 0])
    swap = particles(net, x[:, ::-1].copy(), eq, reversed_eps)
    np.testing.assert_allclose(swap, z, atol=1e-6)
    y = f.target(1)
    t = (y-ref['mu']) @ ref['w']
    g = f.goals()
    a, b = [], []
    for truth, sims, goal, obs in zip(t, z, g, y):
        p = (sims[:, 1:]-sims[:, :1]).reshape(S, 14)
        q = (truth[1:]-truth[0]).reshape(14)
        a.append((np.linalg.norm(p-q, axis=1).mean()-.5*pdist(p).mean())/np.sqrt(14))
        preds = (sims.reshape(S, -1) @ ref['decoder']).reshape(S, 8, 16)+ref['mu']
        plan = (np.linalg.norm(preds-goal, axis=-1)**2).sum(0).argmin()
        costs = np.linalg.norm(obs-goal, axis=-1)**2/16
        b.append(costs[plan]-costs.min())
    stored = np.load(path/f'measures-test-{d}-adaptive-2-0.npy')[i]
    np.testing.assert_allclose(a, stored[:, 0], atol=1e-11)
    np.testing.assert_allclose(b, stored[:, 6], atol=1e-11)
    print(d, '1024 families checked, simulator interpolation max error', err)
    for mode in MODES:
        for pop in range(10):
            for init in (0, 1):
                assert (path/f'{d}-{mode}-{pop}-{init}.pt').is_file()


def tables():
    assert len(pd.read_csv(RESULT/'dev_scores.csv')) == 112
    df = pd.read_csv(RESULT/'test_scores.csv')
    keys = ['domain', 'length', 'effect', 'design']
    assert len(df) == 448 and not df.duplicated(keys+['method']).any()
    matrix = df.pivot(index=keys, columns='method', values='contrast_mse')
    np.testing.assert_allclose(matrix.independent, matrix.adaptive, atol=1e-9)
    tests = pd.read_csv(RESULT/'decisions.csv')
    assert len(tests) == 30
    est = (1-tests.margin*(tests.criterion == 'relative'))*tests.reference-tests.candidate
    np.testing.assert_allclose(est, tests.estimate, atol=1e-8)
    passed = np.where(tests.criterion == 'equivalence',
                      (tests.low > -tests.margin) & (tests.high < tests.margin),
                      tests.low > tests.margin*(tests.criterion == 'positive'))
    np.testing.assert_array_equal(passed.astype(int), tests.passed)
    print('All planned estimates and decisions reconciled.')


if __name__ == '__main__':
    cli = ArgumentParser()
    cli.add_argument('--cache', type=Path, required=True)
    opt = cli.parse_args()
    torch.set_num_threads(1)
    for domain in DOMAINS:
        checks(domain, opt.cache)
    tables()
