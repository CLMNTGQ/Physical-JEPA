"""Produce all packet forecasts before any clean query response is read."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import torch

from panel import JOBS, ROOT, QUERY, key, observed
from learn import ARMS, dictionaries
from controls import outer
from metric_path import Bank, common_path, identity_certificate
from seal import digest

FILES = ("panel.py", "PROTOCOL.md", "metric_path.py", "learn.py", "freeze.py",
         "../model.py", "../partial/latent.py", "../partial/bridge.py",
         "../partial/geometry.py", "../partial/writers.py", "../partial/cross_seal.py",
         "../partial/sources.py", "../partial/design.json", "../teacher/fixture.py",
         "../teacher/controls.py", "../teacher/train.py", "../teacher/target.py",
         "../teacher/seal.py", "../teacher/allocation.py", "../teacher/radius.py",
         "../teacher/repeats.py")


def frozen():
    return {f:sha256((ROOT/f).read_bytes()).hexdigest() for f in FILES}


def read(x, y, edges, weights):
    i, j = edges.T
    z = outer(x[i], y[j]) @ weights
    mix = np.column_stack((np.maximum(-QUERY, 0), 1-abs(QUERY), np.maximum(QUERY, 0)))
    return np.einsum("qk,knd->qnd", mix, z)


def opening(centers, packets, edges, reader):
    if (centers.shape != (2, 8, 4) or packets.dtype != np.uint8
            or packets.shape != (2, 2, 12) or packets.max() >= 8):
        raise ValueError("two dictionaries, with three bits per object, required")
    x, y = [c[p] for c, p in zip(centers, packets)]
    return np.stack([read(a, b, edges, reader) for a, b in zip(x, y)])


def payload(job):
    study = observed(job)
    x, reader, metrics, spectrum, changed = dictionaries(study, job[0])
    banks = [Bank(z) for z in x]
    fresh = study.fresh
    known_and_new = np.stack((x, fresh))
    edges = study.data.query
    receivers = np.stack([read(a, b, edges, reader) for a, b in known_and_new])
    defs, codes, forecasts = [], [], []
    for metric in metrics:
        result = [bank.codes(g, z) for bank, g, z in zip(banks, metric, fresh)]
        centers, p = [np.stack(s) for s in zip(*result)]
        defs.append(centers)
        codes.append(p)
        forecasts.append(opening(centers, p, edges, reader))
    stable = metrics[ARMS.index("stable")]
    radii = [identity_certificate(job[0], k)["either"] for k in range(2)]
    grid, path_defs, path_codes, path_preds = [], [], [], []
    for l, r, centers, p in common_path(banks, stable, fresh):
        grid.append((l, r))
        path_defs.append(centers)
        path_codes.append(p)
        path_preds.append(opening(centers, p, edges, reader))
    for k, name in ((0, "local"), (-1, "stable")):
        j = ARMS.index(name)
        np.testing.assert_array_equal(path_codes[k], codes[j])
        np.testing.assert_array_equal(path_preds[k], forecasts[j])
    return dict(observed=study.repeats, local=known_and_new, edges=edges,
                kernel=reader, teacher_changes=changed, spectrum=spectrum, metrics=metrics,
                centers=np.stack(defs), codes=np.stack(codes), pred=np.stack(forecasts),
                unpacked=receivers, radius=np.array(radii), grid=np.array(grid),
                path_centers=np.stack(path_defs), path_codes=np.stack(path_codes),
                path_pred=np.stack(path_preds))


def run(out):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out.mkdir(exist_ok=False, parents=True)
    files = frozen()
    records = {}
    start = time.monotonic()
    for i, job in enumerate(JOBS):
        array = payload(job)
        records[key(job)] = digest(array)
        np.savez(out/(key(job)+".npz"), **array)
        print(i+1, key(job), round(time.monotonic()-start, 1), flush=True)
    if files != frozen():
        raise ValueError("changed code")
    seal = dict(files=files, arms=ARMS, records=records)
    (out/"forecasts.json").write_text(json.dumps(seal, indent=2, sort_keys=True)+"\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    run(cli.parse_args().out)
