"""Diagnostic without test targets or inferred body mass. Rebuild the exact support bytes."""
from pathlib import Path
import sys
import csv
import numpy as np
import torch

from curve import responses
from curve_open import (codecs, load_model, neural, training, ridge, PANELS, METHODS,
                        SEEDS, N, digest, save)
from panels_capsule import BLOCK


def read(folder, key, sums):
    with np.load(folder/(key+".npz"), allow_pickle=False) as archive:
        values = dict(archive)
    if digest(np.concatenate([a.ravel() for a in values.values()])) != sums[key]:
        raise ValueError(key)
    return responses(values["supports"].reshape(-1, 2, 25))


def run(models, previous, dest):
    torch.set_num_threads(1)
    with (previous/"frozen.csv").open() as f:
        hashes = {r["key"]: r["values_sha256"] for r in csv.DictReader(f)}
    with (dest/"curve_hashes.csv").open() as f:
        packets = {r["key"]: r["support_sha256"] for r in csv.DictReader(f)}
    errors = {}
    train = training()[0]
    for model in METHODS:
        for seed in SEEDS:
            raw = model == "sensor_jepa"
            net, reader = load_model(models, "interventions" if raw else model, seed)
            _, _, x, _ = neural(net, reader, raw)
            s = x[:, 1:].reshape(-1, x.shape[-1])
            decoded = s if raw else ridge(s, train[:, 1:].reshape(-1, 50))(s)
            encoders = list(codecs(responses(decoded.reshape(-1, 2, 25))))
            for panel, _ in PANELS:
                key = f"{panel}_{model}_{seed}"
                full = read(previous, key+"_0", hashes)
                for b in (16, 32):
                    baseline = read(previous, key+"_"+str(b), hashes)
                    errors.setdefault((panel, model, b, "history"), []).append(baseline-full)
                for rule, b, enc, _ in encoders:
                    payload = enc.seal(full)
                    for arm in ("proxy", "catalogue"):
                        if digest(payload) != packets[f"{key}_{b}_{rule}_{arm}"]:
                            raise ValueError("Support changed")
                    errors.setdefault((panel, model, b, rule), []).append(enc.open(payload)-full)
    rows = []
    for (panel, model, bits, rule), values in errors.items():
        data = np.stack(values).reshape(6, N, 2, -1)
        for block, ix in (("1", slice(0, BLOCK)), ("2", slice(BLOCK, N)), ("both", slice(None))):
            e = data[:, ix]
            centered = e-e.mean(axis=-1, keepdims=True)
            rows.append(dict(panel=panel, model=model, bits=bits, rule=rule, block=block,
                             response_rms=np.sqrt(np.mean(e**2)),
                             switch_rms=np.sqrt(2*np.mean(centered**2))))
    save(dest/"fidelity.csv", rows)


if __name__ == "__main__":
    run(*[Path(p) for p in sys.argv[1:]])
