"""Forecast each candidate world separately. Read off-target histories, never query outcomes."""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from common import FAMILIES, FIT, LOADS, ROOT, TILES

sys.path.insert(0, str(ROOT.parent / "experiments/microduck"))
from bank import settings
from common import physics
from evaluate import net_for, predict
from memory import CMDS, SEEDS, TR, Data, history_index, ridge
from projection_audit import check_transform


def read_histories(d, raw):
    xs = []
    for f in FAMILIES[FIT:]:
        np.testing.assert_array_equal(settings(f)[2:], physics(f)[2:])
        with np.load(raw / f"{f}.npz") as r:
            h = r["history"]
        assert h.shape == (3, 12, 3, 3, 2, 8, 20)
        keys, pairs = history_index("primary")
        # Original reference paths and both historical on-tile edges match the old bank exactly.
        for k, w in [(0, 0), (7, 1)]:
            old = d.q[f, keys[w], :, 6:]
            for l in range(3):
                np.testing.assert_array_equal(h[l, k, :, 1:], old[:, 1:])
        v = ((h - d.mean) / d.std).reshape(3, 12, 3, 3, 320)
        xs.append(
            np.concatenate(
                [v, np.broadcast_to(CMDS[pairs].reshape(3, 3, 6), v.shape[:-1] + (6,))], -1
            )
        )
    return np.stack(xs)


def worlds(fn, x):
    # No operation can mix the two tiles. Calls receive only one candidate's records.
    estimates = np.stack([fn(x[:, :, k].reshape(-1, 3, 3, 326)) for k in range(len(TILES))], axis=1)
    return estimates.reshape(len(x), len(LOADS), len(TILES), 8, 2).astype(float) * 1000


def original(d, root, x, out):
    def decode(y):
        return d.physical(y)[:, :, -1, :2]

    xt = d.history()[TR].reshape(TR.stop, -1)
    reg = ridge(xt, d.raw[TR].reshape(TR.stop, -1))
    linear = worlds(lambda h: decode(reg(h.reshape(len(h), -1)).reshape(-1, 8, 208)), x)
    frozen = []
    for seed in SEEDS:
        net = net_for(d, root, "sensor", seed)
        frozen.append(worlds(lambda h: decode(predict(net, h)[0] @ d.dec), x))
    np.savez_compressed(out / "baseline.npz", ridge=linear[None], sensor=np.stack(frozen))
    print("Original sensor forecasts, training-only ridge and original paths verified.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    d = Data(a.root / "families")
    check_transform(d, a.root)
    x = read_histories(d, a.raw)
    a.out.mkdir(exist_ok=True, parents=True)
    original(d, a.root, x, a.out)
