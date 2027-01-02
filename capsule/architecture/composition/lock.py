"""Freeze methods, bytes, readers and held forecasts before any scoring."""
from argparse import ArgumentParser
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np

from worlds import Apparatus, JOBS, QUERIES, law, name
from writer import ALL, PILOT, design, error_bounds, fit, learn, read, seal, table

ROOT = Path(__file__).resolve().parent
ARMS = ("primary", "canonical", "free", "deletion", "table", "known_basis")


def files():
    return {p:sha256((ROOT/p).read_bytes()).hexdigest() for p in
            ("writer.py", "worlds.py", "lock.py", "PROTOCOL.md", "capacity.py", "capacity.json")}


def digest(row):
    h = sha256()
    for k in sorted(row):
        v = np.asarray(row[k])
        if not np.isfinite(v).all():
            raise ValueError(k)
        h.update(str((k, v.shape, v.dtype.str)).encode())
        h.update(np.ascontiguousarray(v).tobytes())
    return h.hexdigest()


def encode(inputs, ids):
    return np.stack([seal(a, i) for a, i in zip(inputs, ids)])


def calibrate(read_grid, eps):
    """No law, seed, clean table, test profile or response enters the selector."""
    pilot = read_grid(PILOT, PILOT)
    plan = design(pilot, eps)
    y = read_grid(*plan["train"])
    if not np.array_equal(y[:, :6, :6], pilot):
        raise ValueError("pilot observations changed")
    return dict(plan, **learn(plan, y, eps), y=y)


def freeze(job):
    seed, eps = job
    device = Apparatus(job)
    state = calibrate(device.grid, eps)
    train, y = state["train"], state["y"]
    edges = device.edges()
    if not np.array_equal(edges, sorted(product(*train))):
        raise ArithmeticError("unexpected edge")
    held = np.stack([np.setdiff1d(ALL, row) for row in train])
    state.update(held=held, edges=edges)
    # The privileged comparison enters only after every data-based choice.
    choices = dict(state, table=state["canonical"], known_basis=law(seed))
    for label in ARMS:
        sel = choices[label]
        packets = encode(held, sel)
        tr = encode(train, sel)
        if label == "table":
            kernel, exists = table(tr, y)
            state["covered"] = exists
        else:
            kernel = fit(tr, y)
        if label == "primary":
            try:
                state["bounds"] = error_bounds(tr, packets, eps)
            except ValueError:
                state["bounds"] = np.full(3, -1.)
        state["choice_"+label] = sel
        state["packet_"+label] = packets
        state["reader_"+label] = kernel
    for label in ARMS:
        state["forecast_"+label] = read(*state["packet_"+label], QUERIES,
                                        state["reader_"+label])
    return state


def run(out):
    initial = files()
    out.mkdir(exist_ok=False, parents=True)
    records = {}
    for job in JOBS:
        record = freeze(job)
        records[name(job)] = digest(record)
        np.savez(out/(name(job)+".npz"), **record)
    if initial != files():
        raise ValueError("files changed")
    data = dict(files=initial, arms=ARMS, records=records)
    (out/"forecasts.json").write_text(json.dumps(data, sort_keys=True, indent=2)+"\n")


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    run(cli.parse_args().out)
