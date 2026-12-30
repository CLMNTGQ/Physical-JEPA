"""Follow-up. Reuse exactly the previously sealed bits, including the body message."""
import sys
from pathlib import Path
import numpy as np
import torch

from common import infer
from mass import infer_training_ratio, reference, transfer
from reopen import (estimate_components, training, ACTIONS, SEEDS, METHODS, digest,
                    both_assignments, save)


def run(models, dest):
    torch.set_num_threads(1)
    dest.mkdir(exist_ok=True, parents=True)
    target = infer_training_ratio(*training())
    rows = []
    for model in METHODS:
        for seed in SEEDS:
            for panel, rate, body, supports, packet in estimate_components(
                    models, model, seed, target, paired=True):
                key = f"{panel}_{model}_{seed}_{rate}"
                b, s = both_assignments(body, supports)
                h = reference(s, ACTIONS, "linear")
                data = {}
                for rule, r in infer(b, s).items():
                    y = transfer(h, r[..., None]) * (1000.*ACTIONS[:, None])
                    data[rule] = y[:, 0]-y[:, 1]
                    data[rule+"_ratio"] = r
                np.savez(dest/(key+".npz"), **data)
                rows.append(dict(panel=panel, model=model, seed=seed, bits=rate, key=key,
                                 packet_sha256=packet,
                                 values_sha256=digest(np.concatenate([a.ravel() for a in data.values()]))))
        print("Paired", model, flush=True)
    save(dest/"paired.csv", rows)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
