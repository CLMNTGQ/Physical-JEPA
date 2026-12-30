"""Choose missing sign axes without using the scored speed or radius.

All grids come from one archived predictor. Development diagnostic only.
Indices in the JSON are one-based. Masks must be constant within each fold.
"""
from itertools import product
import json

import numpy as np

from audit import ACTIONS, HERE, frozen_grid, rounded, codec
from demo import decode
from writer import writer_floor


def seal_signs(signs, drop):
    """Five active bits, with the remaining three bits of one byte set to zero."""
    if len(signs) != 6 or drop not in range(6) or not np.isin(signs, (-1, 1)).all():
        raise ValueError("expected six signs and a zero-based axis")
    return np.packbits(np.delete(signs, drop) > 0, bitorder="little").tobytes()


def open_signs(params, body, support, drops, radius, speed):
    """A fixed average over four completions, without access to the actual omitted bits."""
    def messages(role, packet, drop):
        if len(packet) != 1 or packet[0] >= 32 or drop not in range(6):
            raise ValueError("invalid five-bit packet")
        c = codec(params, role)
        values = np.unpackbits(np.frombuffer(packet, np.uint8), bitorder="little")[:5]
        signs = np.stack([np.insert(2.*values-1, drop, sign) for sign in (-1, 1)])
        old = c.seal(c.mean + (signs * radius * c.sd) @ c.axes)
        return [v.tobytes().hex() for v in old]
    bs = messages("body", body, drops[0])
    ss = messages("support", support, drops[1])
    return np.mean([decode(params, b, s, speed) for b, s in product(bs, ss)], axis=0)


def completion_average(f, i, j):
    """Vectorized version of open_signs on a Cartesian grid in product order."""
    rows = np.arange(64) ^ (1 << (5-i))
    cols = np.arange(64) ^ (1 << (5-j))
    return (f + f[rows] + f[:, cols] + f[rows][:, cols]) / 4.


def evaluate_grid(f, codes):
    result = np.empty((6, 6, 3))
    for i, j in product(range(6), repeat=2):
        floor, _ = writer_floor(f[None], codes[i], codes[j])
        residual = f - completion_average(f, i, j)
        worst = np.ptp(residual, axis=1).max()
        # Independent uniform support draws with replacement, same body.
        rms = np.sqrt(2 * np.mean(residual.var(1)))
        if floor > worst + 1e-8:
            raise AssertionError("decoder beat the exact lower bound")
        result[i, j] = floor, worst, rms
    return result


def choose(calibration):
    def argmin(values):
        return tuple(int(i) for i in np.unravel_index(values.argmin(), values.shape))
    return {"last_axis": (5, 5),
            "floor": argmin(calibration[..., 0].max(0)),
            "direct_max": argmin(calibration[..., 1].max(0)),
            "direct_rms": argmin((calibration[..., 2]**2).mean(0))}


def evaluate():
    with np.load(HERE.parent / "shared.npz", allow_pickle=False) as archive:
        params = dict(archive)
    for role in ("body", "support"):
        assert np.argmin(params[role+"_sd"]) == 5
    bits = np.array(list(product((-1., 1.), repeat=6)))
    codes = [np.delete(bits, i, axis=1) for i in range(6)]
    cells = {}
    for radius, k in product((.5, 1., 2.), range(len(ACTIONS))):
        x = frozen_grid(params, bits, radius, k)[1][..., 0]
        cells[radius, k] = evaluate_grid(x, codes)
    rows = []
    for (radius, k), metrics in cells.items():
        calibration = np.stack([v for (r, a), v in cells.items() if r != radius and a != k])
        assert len(calibration) == 4
        selected = choose(calibration)
        rows.append(dict(radius=radius, speed=float(ACTIONS[k]), choices={
            name: dict(drop=[i+1, j+1], floor=float(metrics[i, j, 0]),
                       maximum=float(metrics[i, j, 1]), rms=float(metrics[i, j, 2]))
            for name, (i, j) in selected.items()}))
    return rows


if __name__ == "__main__":
    print(json.dumps(rounded(evaluate()), indent=2, allow_nan=False))
