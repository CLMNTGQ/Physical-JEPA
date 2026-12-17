"""Post hoc paired analysis at the level of one family, seed and horizon.

Use only sealed predictions. Future embeddings are used here for diagnostics
after plan selection. This file never trains or chooses a model.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from finite import ROOT, write_csv
from transfer_score import measure, frozen, digest
from transfer_model import SYSTEMS, domain, output_data, encode_outcomes
from transfer_worlds import objectives


def run(folder):
    torch.set_num_threads(1)
    reference = pd.read_csv(ROOT/'results/v2/transfer_test_hashes.csv').set_index('system')
    scores = pd.read_csv(ROOT/'results/v2/transfer_test_scores.csv')
    rows = []
    for system in SYSTEMS:
        d = domain(system)
        seeds = int(reference.loc[system, 'seeds'])
        assert digest(folder, 'test', system, seeds) == reference.loc[system, 'sha256']
        ground = output_data(folder, system, 'test')
        with np.load(folder/f'{d}-test-out.npz') as data:
            costs = objectives(d, data['trace'], data['peak'])[..., 2:3]
        for j in range(seeds):
            target = encode_outcomes(frozen(folder, system, j), ground)
            with np.load(folder/f'choices-test-{system}-{j}.npz') as raw:
                def error(key):
                    # Family, path, duration, plan, latent coordinate.
                    return ((raw[key]-target[:, None])**2).mean((1, 3, 4))
                improves = error('updated_latent') < error('initial_latent')
                def loss(key):
                    return measure(raw[key][..., 2:3], costs)[..., 0]
                b, o, r = [loss(k) for k in ('base', 'updated', 'recalibrated')]
            assert improves.shape == r.shape == (384, 2)
            sel = scores[(scores.system == system) & (scores.seed == j) & (scores.goal == 'peak')]
            m = sel.groupby('method').regret.mean()
            np.testing.assert_allclose([b.mean(), o.mean(), r.mean()], m[['base','updated','recalibrated']],
                                       rtol=0, atol=1e-9)
            # With four actions, both plans may be wrong yet have different costs.
            saved = np.maximum(o-r, 0).mean()
            lost = np.maximum(r-o, 0).mean()
            np.testing.assert_allclose(saved-lost, m.updated-m.recalibrated, atol=1e-9)
            rows.append(dict(system=system, seed=j, decisions=r.size,
                             lower_mse=improves.mean(),
                             lower_mse_higher_cost_old=(improves & (o > b)).mean(),
                             lower_mse_higher_cost_refit=(improves & (r > b)).mean(),
                             lower_mse_lower_cost_old=(improves & (o < b)).mean(),
                             lower_mse_lower_cost_refit=(improves & (r < b)).mean(),
                             refit_helps=(r < o).mean(), refit_hurts=(r > o).mean(),
                             saved=saved, lost=lost,
                             perfect_old_selection=np.minimum(b, o).mean(),
                             perfect_matched_selection=np.minimum(b, r).mean()))
    write_csv('v2/decision_check.csv', rows)
    print(pd.DataFrame(rows).drop(columns='seed').groupby('system').mean().T.round(7).to_string())


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--cache', type=Path, required=True)
    run(cli.parse_args().cache)
