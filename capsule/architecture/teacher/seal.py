"""Only calibration inputs may be requested here. Cache immutable predictions."""
import argparse
from hashlib import sha256
import json
from itertools import product
from multiprocessing import get_context
from pathlib import Path
import time

import numpy as np
import torch

import controls
from fixture import HELD, SEEDS, TRAIN, WIDTHS, World, calibration, failure_controls
from train import ARMS, Batch, outputs, train

ROOT = Path(__file__).resolve().parent
SIMPLE = ("zero", "group", "squared", "sign")
NAMES = (*ARMS, *SIMPLE)
JOBS = list(product(SEEDS, HELD, WIDTHS))


def freeze():
    return {f:sha256((ROOT/f).read_bytes()).hexdigest() for f in
            ("PROTOCOL.md", "controls.py", "fixture.py", "target.py", "train.py",
             "seal.py", "../model.py", "../partial/latent.py", "../partial/bridge.py")}


def digest(payload):
    h = sha256()
    for k in sorted(payload):
        a = np.asarray(payload[k])
        if not np.isfinite(a).all():
            raise ValueError(k)
        h.update(str((k, a.dtype.str, a.shape)).encode())
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def key(job):
    return "_".join(map(str, job))


def evidence(seed, layout):
    world = World(seed)
    panel = calibration(world, layout)
    if len(world.requests) != 1:
        raise ValueError("unexpected evidence")
    i, q = world.requests[0]
    assert np.array_equal(i, panel.observed) and np.array_equal(q, TRAIN)
    assert not set(map(tuple, i)) & set(map(tuple, panel.query))
    assert len(np.unique(i, axis=0)) == 112 and len(panel.query) == 32
    return panel


def entry(args):
    job, out = args
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    seed, layout, bits = job
    panel = evidence(seed, layout)
    batch = Batch(panel)
    rows = {}
    for arm in NAMES:
        if arm in SIMPLE:
            values, size = controls.predict(panel, arm, bits)
            metadata = dict(bytes=size, packet_bytes=(bits+7)//8 if arm != "zero" else 0)
        else:
            model, initial = train(batch, seed, bits, arm)
            values, final, metadata = outputs(model, batch, bits, arm)
            metadata.update(initial=initial, final=final)
        np.savez(out/(key(job)+"_"+arm+".npz"), **values)
        rows[arm] = dict(digest=digest(values), **metadata)
    data = dict(panel=digest(vars(panel)), arms=rows)
    (out/(key(job)+".json")).write_text(json.dumps(data, allow_nan=False))
    return key(job)


def run(out, workers):
    out.mkdir(exist_ok=False, parents=True)
    guards = failure_controls()
    if guards != dict(covariance_rank=8, teacher_norm=0., measured_change=4.,
                      same_histories=True, minimum_error=4., nonlinear_spurious=8.):
        raise ValueError(guards)
    locked = freeze()
    start = time.monotonic()
    with get_context("fork").Pool(workers) as pool:
        for i, done in enumerate(pool.imap_unordered(entry, [(j, out) for j in JOBS]), 1):
            print(i, done, round(time.monotonic()-start, 1), flush=True)
    if locked != freeze():
        raise ValueError("training code changed during execution")
    jobs = {key(j):json.loads((out/(key(j)+".json")).read_text()) for j in JOBS}
    (out/"sealed.json").write_text(json.dumps(dict(files=locked, controls=guards, jobs=jobs),
                                              sort_keys=True, separators=(",", ":"), allow_nan=False)+"\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--workers", type=int, default=4)
    args = cli.parse_args()
    run(args.out, args.workers)
