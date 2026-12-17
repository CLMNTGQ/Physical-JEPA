"""Generate training data and fit a fixed list of paired initializations."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import numpy as np
import torch
from model import DOMAINS, METHODS, prepare, train

if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--cache', type=Path, required=True)
    cli.add_argument('--begin', type=int, default=0)
    cli.add_argument('--end', type=int, default=3)
    cli.add_argument('--jobs', type=int, default=5)
    args = cli.parse_args()
    args.cache.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    if args.begin == 0:
        for d in DOMAINS:
            parts = prepare(d)
            print(d, 'predictive eigenvalues', parts['val'], flush=True)
            np.savez(args.cache/f'{d}-train.npz', **parts)
    tasks = product([args.cache], DOMAINS, METHODS, range(args.begin, args.end))
    with ProcessPoolExecutor(args.jobs) as pool:
        for i, done in enumerate(pool.map(train, tasks)):
            print(i, done, flush=True)
