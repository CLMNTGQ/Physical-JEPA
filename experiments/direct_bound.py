"""Last path feasibility control, on scalar stance only. No selection is trained."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from decoders import Checkpoint, choose
from finite import ROOT, write_csv
from learn import fit, features
from mechanics import simulate
from path_bound import pilot
from width_score import load
from width_train import N


def one(args):
    folder, j, x = args
    torch.set_num_threads(1)
    xr, obs, c = load(folder, 'walk', 'v2_read')
    # Matched 128 cost groups only. No future measurements enter training.
    net, state, _, _ = fit(xr, np.zeros_like(obs), c, 'labels128', 40000+j)
    scores = features(net, state, x, 'labels128')[..., 0]
    return (scores.mean(1)*state['sigma']+state['mu']).argmin(-1)


def main(args):
    torch.set_num_threads(1)
    x, q = pilot('walk')
    with ProcessPoolExecutor(args.jobs) as pool:
        selected = np.array(list(pool.map(one, [(args.cache, j, x) for j in range(N)])))
    goals = simulate('walk', q)[1]
    direct = np.take_along_axis(goals[None], selected[..., None], -1)[..., 0]-goals.min(1)
    old = pd.read_csv(ROOT/'results/v2/paths.csv')
    pilot_rows = old[(old.domain == 'walk') & (old.config == 'k1')].sort_values('seed')
    assert np.array_equal(pilot_rows.seed, np.arange(N))
    table = [dict(seed=j, direct=cost.mean(), perfect_choice=row.oracle,
                  ceiling=cost.mean()-row.oracle, margin=row.margin)
             for j, (cost, row) in enumerate(zip(direct, pilot_rows.itertuples()))]
    write_csv('v2/direct_bound.csv', table)
    print(pd.DataFrame(table).mean())


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--jobs', type=int, default=3)
    main(p.parse_args())
