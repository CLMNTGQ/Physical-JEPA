"""Recompute the peak-goal endpoints from frozen arrays without importing model code.

This independent implementation of the scoring arithmetic shares model outputs
and simulation data with the main scorer. It is not external replication.
"""
import argparse
import csv
from pathlib import Path
import numpy as np


def bootstrap(delta):
    gen = np.random.default_rng(70802)
    ns, ng = delta.shape
    samples = np.empty(10000)
    for start in range(0, len(samples), 100):
        seeds = gen.integers(ns, size=(100, ns))
        families = gen.integers(ng, size=(100, ng))
        for i in range(100):
            samples[start+i] = delta[np.ix_(seeds[i], families[i])].mean()
    return np.quantile(samples, [.00625, .99375])


def peak(world):
    with np.load(world, allow_pickle=False) as data:
        last = data['trace'][:, :, :, -1].astype(float)
        peaks = data['peak']
    if world.name.startswith('push'):
        return ((last[..., 0]-np.array([.22, 1.10])[None, :, None])**2
                +.55*peaks**2+.08*last[..., 1].astype("float32")**2)
    # Use the same single-precision terminal coordinates as the simulator.
    return (last[..., 0].astype('float32')-1.)**2+.14*peaks**2


def check(folder, root):
    def read(name):
        with (root/(name+'.csv')).open() as f:
            return list(csv.DictReader(f))

    locked = read('transfer_effects')
    scores = read('transfer_test_scores')
    rows = []
    for model in ('push', 'spring', 'pixels'):
        world = 'spring' if model == 'spring' else 'push'
        true_cost = peak(folder/f'{world}-test-out.npz')
        assert true_cost.shape == (384, 2, 4)
        ref = {(int(r['seed']), r['method'], float(r['seconds'])): float(r['regret'])
               for r in scores if r['goal'] == 'peak' and r['system'] == model}
        losses = {}
        for seed in range(16):
            with np.load(folder/f'choices-test-{model}-{seed}.npz', allow_pickle=False) as fit:
                for method in sorted(set(k[1] for k in ref)):
                    plan = np.argmin(fit[method][..., 2], axis=-1)
                    i, j = np.indices(plan.shape)
                    reg = true_cost[i, j, plan]-true_cost.min(axis=2)
                    for h, t in enumerate((.6, 1.4)):
                        assert abs(reg[:, h].mean()-ref[seed, method, t]) < 1e-8
                    losses.setdefault(method, []).append(reg.mean(axis=1))
        losses = {name: np.array(values) for name, values in losses.items()}
        for name in ('head_repair', 'system_gain', 'extended', 'update_cost'):
            if name == 'update_cost':
                delta = losses['updated']-losses['base']
            else:
                r, = [r for r in locked if r['system'] == model and r['comparison'] == name]
                delta = losses[r['reference']]-losses['recalibrated']
            lo, hi = bootstrap(delta)
            if name != 'update_cost':
                np.testing.assert_allclose([delta.mean(), lo, hi],
                                           [float(r[c]) for c in ('effect', 'low9875', 'high9875')],
                                           rtol=0, atol=1e-8)
            seed_means = delta.mean(axis=1)
            leave_one_out = (seed_means.sum()-seed_means)/(len(seed_means)-1)
            rows.append(dict(system=model, comparison=name, effect=delta.mean(), low9875=lo,
                             high9875=hi, median_seed=np.median(seed_means),
                             loo_min=leave_one_out.min(), loo_max=leave_one_out.max(),
                             positive=int((seed_means > 0).sum())))
    with (root/'score_check.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        for row in rows:
            writer.writerow({k: format(v, '.10g') if isinstance(v, float) else v for k,v in row.items()})
    print('All peak scores and nine paired contrasts checked. Update cost is post hoc.')


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--cache', type=Path, required=True)
    check(cli.parse_args().cache, Path(__file__).resolve().parents[1]/'results/v2')
