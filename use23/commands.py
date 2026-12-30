"""Read-only audit of existing threshold forecasts by command and family block."""
import argparse
import csv
import hashlib
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PILOT = HERE.parent / 'mode_test'
sys.path.insert(0, str(PILOT))
from experiment import ACTIONS, BLOCK, CASES, KY, outcomes, save, source

SEEDS = tuple(str(i) for i in range(1801, 1807))
NEURAL = ('interventions', 'fixed', 'jepa', 'direct_both', 'direct', 'signed')
METHODS = NEURAL + ('kernel', 'signed_kernel', 'linear')
N = 2*BLOCK
COMMANDS = ('0.24', '0.42', '0.60', '0.60-0.24')


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def verify_packet(mode):
    off, on = source(mode, 0), source(mode, 1)
    if off.shape != (384, 3, 2, 25) or on.shape != off.shape:
        raise ValueError('Unexpected packet')
    for index, expected in enumerate((off, on)):
        mixed = off.copy()
        mixed[:, :, index] = on[:, :, index]
        np.testing.assert_array_equal(mixed, expected)


def signed(values):
    return values[..., 0, :, 9] - values[..., 1, :, 9]


def verify(array, model, records):
    seeds = SEEDS if model in NEURAL else ('',)
    if array.shape != (len(seeds), len(CASES), 2*N, 2, 3, 25):
        raise ValueError('Unexpected forecast array')
    for i, seed in enumerate(seeds):
        for j, (mode, b) in enumerate(CASES):
            h = hashlib.sha256(array[i,j,:N].astype('<f8').tobytes()).hexdigest()
            if records[mode, str(b), model, seed] != h:
                raise ValueError(f'Forecast mismatch {mode}/{b}/{model}/{seed}')


def frozen(path):
    """The first half of each forecast tensor holds the unrotated histories."""
    fit = {(r['mode'], r['threshold'], r['model'], r['seed']):r['sha256']
           for r in rows(PILOT/'results/fits.csv')}
    data = {}
    with np.load(path, allow_pickle=False) as archive:
        for name in METHODS:
            forecast = archive[name]
            verify(forecast, name, fit)
            data[name] = signed(forecast[:, :, :N])
            del forecast
    return data


def commands(x):
    return np.concatenate((x, x[..., 2:3]-x[..., :1]), axis=-1)


def rms(x):
    return np.sqrt(np.mean(x*x))


def score(y, p):
    e = p-y
    return dict(truth_rms_mm=rms(y), predicted_rms_mm=rms(p),
                bias_mm=e.mean(), rmse_mm=rms(e))


def check_swaps(mode, target, shifts, refs):
    # Existing latent swaps pool all three query speeds. Weak-only changes are zero.
    for model in ('interventions', 'fixed'):
        for i, seed in enumerate(SEEDS):
            for block, ids in enumerate((slice(0, BLOCK), slice(BLOCK, N)), start=1):
                for label in ('self','weak','strong','all'):
                    p = 0 if label in ('self','weak') else shifts[model][i,ids]
                    expected = refs[model,seed,str(block),mode+'0',mode+'1',label]
                    np.testing.assert_allclose(np.mean((p-target[ids])**2), expected,
                                               rtol=0, atol=1e-5)


def run(archive, output, fit_output=None):
    np.testing.assert_array_equal(ACTIONS, [.24,.42,.60])
    frozen_d = frozen(archive)
    prior = {(r['mode'],r['model']):r for r in rows(PILOT/'threshold.csv')}
    swaps = {(r['encoder'],r['seed'],r['block'],r['source'],r['donor'],r['swap']):
             float(r['mse_mm2']) for r in rows(PILOT/'latent_results/swaps.csv')}
    table, losses = [], []
    for mode in KY:
        verify_packet(mode)
        off, on = [CASES.index((mode,b)) for b in (0,1)]
        target = signed(outcomes(mode,1))-signed(outcomes(mode,0))
        shifts = {m:x[:,on]-x[:,off] for m,x in frozen_d.items()}
        shifts['zero'] = np.zeros_like(target)[None]
        check_swaps(mode, target, shifts, swaps)
        for name, shift in shifts.items():
            for block, ids, field in [('1',slice(0,BLOCK),'first_mm'),
                                      ('2',slice(BLOCK,N),'second_mm'),
                                      ('both',slice(None),'rmse_mm')]:
                y, p = target[ids], shift[:,ids]
                np.testing.assert_allclose(rms(p-y), float(prior[mode,name][field]),
                                           rtol=1e-9, atol=1e-11)
                actual, predicted = commands(y), commands(p)
                if block != 'both':
                    seeds = SEEDS if name in NEURAL else ('',)
                    for seed, error in zip(seeds, predicted-actual, strict=True):
                        values = dict(zip(COMMANDS, (error**2).mean(axis=0), strict=True))
                        losses.append(dict(mode=mode, model=name, block=block, seed=seed, **values))
                for j, speed in enumerate(COMMANDS):
                    table.append(dict(mode=mode, command_m_s=speed, model=name, block=block,
                                      families=len(y), fits=len(p),
                                      **score(actual[:,j], predicted[:,:,j])))
    save(output, table)
    if fit_output is not None:
        save(fit_output, losses)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--fits', type=Path, help='Also export per-fit block MSEs in mm²')
    args = parser.parse_args()
    run(args.archive, args.output, args.fits)
