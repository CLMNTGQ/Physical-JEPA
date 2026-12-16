"""Build a self-contained replay from saved fits. Only the guide uses selected cases."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from evaluate import predict, regret, RESULTS
from records import support, outcomes, simulate
from mechanics import DT

METHODS = ('cross', 'predict', 'labels128', 'direct', 'trace')
DOMAIN = 'grasp'


def export(cache):
    torch.set_num_threads(1)
    n = int(pd.read_csv(RESULTS/'selection.csv').set_index('domain').loc[DOMAIN, 'n_locked'])
    s = support(DOMAIN, 'test', n)
    scores = [predict(cache, DOMAIN, m, 0, s.features)[0] for m in METHODS]
    # Generate targets only after the models have chosen. No fit or hyperparameter search.
    picks = np.array([x.argmin(-1) for x in scores])
    obs, costs, _ = outcomes(DOMAIN, 'test', n)
    optimal = costs.argmin(-1)
    stats = pd.read_csv(RESULTS/'mechanics_test.csv')
    stats = stats[stats.domain == DOMAIN]
    fit = stats[stats.seed == 0].set_index('method')
    assert np.array_equal(obs[:, 0, ..., :36], obs[:, 1, ..., :36])
    assert np.array_equal(s.features[:, 0, ..., :216], s.features[:, 1, ..., :216])
    for m, raw, selected in zip(METHODS, scores, picks):
        assert abs(regret(raw, costs).mean()-fit.loc[m, 'regret']) < 1e-8
        assert abs((selected == optimal[:, None]).mean()-fit.loc[m, 'correct']) < 1e-8
    # Zero-based indices. Examples illustrate effects, never their prevalence.
    j, _, light, full, _ = picks
    controls_ok = (light[:, 0] == optimal).all(1) & (full[:, 0] == optimal).all(1)
    change = optimal[:, 0] != optimal[:, 1]
    ids = [int(np.flatnonzero(controls_ok & condition)[0]) for condition in (
        (j[:, 0] != j[:, 1]).any(1),
        change & (j[:, 0] == optimal).all(1),
        ~change & (j[:, 0, 0] != j[:, 0, 1]),
    )]
    focus = int(np.flatnonzero(j[ids[0], 0] != j[ids[0], 1])[0])
    markers = s.features[:, :, :, 0, -4:-1].astype(int)
    assert (markers[ids[0], 0, focus] != markers[ids[0], 1, focus]).any()
    # Both possible worlds share the same entire support. The hidden response alone changes.
    hidden, alt, _ = simulate(DOMAIN, np.array([-1., 1.]))
    assert len(set(alt.argmin(-1))) == 2
    agg = stats.groupby('method')[['correct', 'regret']].mean().loc[list(METHODS)]
    height = obs[:, 0, :, :, :36:3].astype(float)
    assert height.shape == (n, 2, 2, 12)
    # Convert the recorded fraction of commanded displacement to physical cm.
    # This is the accumulated jaw motion in mechanics.grasp at the sample times.
    jaw = (.36*np.sin(np.pi*(np.arange(120)+.5)/120)**2*DT).cumsum()[9::10]*100
    assert np.isclose(jaw[-1], 10.8)
    return dict(n=n, ids=ids, focus=focus, means=agg.values.tolist(),
                choices=picks.transpose(1, 2, 3, 0).tolist(),
                markers=markers.tolist(), force=(4*s.trace[..., 0, -1, 2]).round(6).tolist(),
                costs=costs.round(10).tolist(), height=(height*jaw).round(6).tolist(),
                hidden=dict(costs=alt.tolist(), height=(hidden[..., 0]*jaw).round(6).tolist()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache', type=Path, default=Path('.physical-jepa-cache'))
    parser.add_argument('--output', type=Path, default=Path('Physical-JEPA-Demo.html'))
    args = parser.parse_args()
    data = export(args.cache)
    source = Path(__file__).with_name('replay.html').read_text(encoding='utf-8')
    assert source.count('__RESULTS__') == 1
    args.output.parent.mkdir(exist_ok=True, parents=True)
    js = json.dumps(data, allow_nan=False, separators=(',', ':'))
    args.output.write_text(source.replace('__RESULTS__', js), encoding='utf-8')
    print('Replay checked against held-out results.', data['n'], 'groups, guide', data['ids'])
