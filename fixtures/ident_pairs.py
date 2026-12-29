"""Post hoc evaluator. Reuse 192 crossed physical draws under both memory laws."""
import argparse
from pathlib import Path

import numpy as np

from dynamics import simulate
from ident_check import effect, write
from panels import ACTIONS, SOURCE, design


def audit(dt):
    m, k, tau, _, _ = design('cross')
    laws = np.array([1, 2])[:, None, None, None]
    body = simulate(m[:, None, None], 200., .16, SOURCE, laws, dt)
    material = simulate(1., k[..., None], tau[..., None], SOURCE, laws, dt)
    h = np.concatenate((body, material), axis=2)
    d = simulate(m[:, None, None], k[..., None], tau[..., None], ACTIONS, laws, dt)
    gap = effect(d[1]) - effect(d[0])
    diff = np.max(abs(h[1] - h[0]), axis=(1, 3))
    for j in range(len(m)):
        yield dict(dt_ms=1000 * dt, family=j, exact_weak=int(diff[j, 0] == 0.),
                   max_weak_diff_mm=diff[j, 0], max_strong_diff_mm=diff[j, 1],
                   weak_peak_mm=np.max(h[:, j, :, 0]), delta_024_mm=gap[j, 0],
                   delta_042_mm=gap[j, 1], delta_060_mm=gap[j, 2],
                   pair_bound_mm2=np.mean(gap[j]**2)/4 if diff[j, 0] == 0. else 0.)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('out', type=Path)
    folder = cli.parse_args().out
    folder.mkdir(exist_ok=True, parents=True)
    write(folder / 'paired.csv', (r for dt in (.002, .00025) for r in audit(dt)))
