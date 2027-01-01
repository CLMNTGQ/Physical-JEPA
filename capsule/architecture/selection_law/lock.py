"""Lock every message and prediction before scoring unobserved combinations."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import torch

from worlds import JOBS, LAYOUTS, QUERIES, calibration, edges, name, sensors
from writer import ARMS, CHOICES, FITS, bits, fit, products, read, seal

BASE = Path(__file__).resolve().parent


def files():
    return {f:sha256((BASE/f).read_bytes()).hexdigest() for f in
            ("worlds.py", "writer.py", "boundary.py", "../model.py", "lock.py", "PROTOCOL.md")}


def digest(row):
    h = sha256()
    for k in sorted(row):
        v = np.asarray(row[k])
        if not np.isfinite(v).all():
            raise ValueError(k)
        h.update(str((k, v.shape, v.dtype.str)).encode())
        h.update(np.ascontiguousarray(v).tobytes())
    return h.hexdigest()


def forecasts(seed, fitted):
    # The writers act separately, before the edge layout or commands enter.
    fresh = sensors(seed, fresh=True)
    packets = np.stack([[seal(x, k) for x, k in zip(fresh, strategy)]
                        for strategy in CHOICES])
    if packets.max() >= 8 or packets.dtype != np.uint8:
        raise ArithmeticError("invalid code")
    means, weights = fitted["means"], fitted["kernel"]
    values, full = [], []
    for layout in LAYOUTS:
        query = edges(layout)
        values.append([read(p, s, means, weights, query, QUERIES)
                       for p, s in zip(packets, CHOICES)])
        at_knots = products(*bits(fresh), query) @ weights
        full.append((at_knots[:-1]+at_knots[1:])/2)
    return dict(packets=packets, prediction=np.array(values), full=np.array(full))


def run(out):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out.mkdir(exist_ok=False, parents=True)
    locked, previous, records = files(), {}, {}
    start = time.monotonic()
    for i, job in enumerate(JOBS):
        seed = job[0]
        p = calibration(job)
        obs = dict(local=p.history, views=p.views, bound=np.array(p.bound),
                   setting=np.array(p.setting))
        fingerprint = (seed, digest(obs))
        if fingerprint not in previous:
            fitted = fit(p, seed)
            previous[fingerprint] = dict(fitted, **forecasts(seed, fitted))
        row = dict(obs, **previous[fingerprint])
        np.savez(out/(name(job)+".npz"), **row)
        records[name(job)] = digest(row)
        print(i+1, name(job), round(time.monotonic()-start, 1), flush=True)
    if locked != files() or len(previous) != 36:
        raise ValueError("unexpected inputs")
    d = dict(files=locked, arms=ARMS, fits=FITS, records=records)
    (out/"forecasts.json").write_text(json.dumps(d, indent=2, sort_keys=True)+"\n")


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    run(cli.parse_args().out)
