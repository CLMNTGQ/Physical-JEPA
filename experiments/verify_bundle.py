"""Replay frozen models from exported, permuted observations without any refitting."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from bridge import DOMAINS, SPLITS, apply_policy, permutation, restore
from evaluate import predict, regret, RESULTS
from learn import METHODS, NSEED
from records import outcomes


def check(root):
    torch.set_num_threads(1)
    for entry in (root/'SHA256SUMS').read_text().splitlines():
        digest, name = entry.split('  ')
        assert sha256((root/name).read_bytes()).hexdigest() == digest, name
    for split in SPLITS:
        table = pd.read_csv(RESULTS/('mechanics_'+split+'.csv')).set_index(['domain', 'method', 'seed'])
        groups = pd.read_csv(RESULTS/('groups_'+split+'.csv')).set_index('domain')
        for d in DOMAINS:
            f = root/'inputs'/(d+'-'+split+'.npy')
            x = np.load(f, allow_pickle=False)
            ix = permutation(d, split)
            feats = x[np.argsort(ix)].reshape(-1, 2, 2, 2, 220)
            assert np.array_equal(feats[:, 0, ..., :216], feats[:, 1, ..., :216])
            assert np.array_equal(feats[:, :, 0, ..., :144], feats[:, :, 1, ..., :144])
            assert (feats[..., -1] == np.array([-1., 1.])).all()
            # Send one plan pair at a time through the NumPy interface.
            constant = apply_policy(f, lambda row: row[:, -1])
            assert (restore(constant, d, split).argmin(-1) == 0).all()
            for invalid in [constant[:-1], np.full_like(constant, np.nan)]:
                try:
                    restore(invalid, d, split)
                except ValueError:
                    continue
                raise AssertionError('malformed forecasts accepted')
            locked = {}
            digest = sha256()
            for m in METHODS:
                for seed in range(NSEED):
                    values = predict(root/'cache', d, m, seed, feats)
                    for pred in values[:3]:
                        digest.update(pred.astype('<f8').tobytes())
                    external = values[0].reshape(-1, 2)[ix]
                    locked[m, seed] = restore(external, d, split)
            assert digest.hexdigest() == groups.loc[d, 'prediction_sha256']
            costs = outcomes(d, split, len(feats))[1]
            for (method, seed), pred in locked.items():
                target = table.loc[d, method, seed]
                assert abs(regret(pred, costs).mean()-target.regret) < 1e-8
                acc = (pred.argmin(-1) == costs.argmin(-1)[:, None]).mean()
                assert abs(acc-target.correct) < 1e-8
            print(d, split, len(feats), 'groups.', len(locked), 'fits and forecast hash verified.', flush=True)


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Run without -O')
    p = argparse.ArgumentParser()
    p.add_argument('folder', type=Path)
    check(p.parse_args().folder)
