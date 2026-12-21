"""Public specification and checks for the two independent studies."""

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
FAMILIES = tuple(range(256, 272)) + tuple(range(320, 352))
FIT = 16
LOADS = (15.0, 67.5, 120.0)
# Time constant (ms), damping ratio, sliding friction.
TILES = ((20, 1.0, 1.0), (20, 1.0, 0.55), (65, 1.0, 1.0)) + tuple(
    (t, z, 0.55) for t in (35, 65, 95) for z in (0.7, 1.0, 1.3)
)
GOALS = np.array([[0, 0], [100, 0], [180, -70], [180, 70], [250, 0]], float)
RADII = (10, 25, 50, 100)
FEES = (0.0, 0.01, 0.05, 0.10)
ARMS = (6, 2)
FIELDS = ("id", "xy", "upright", "bit_input", "fork_xy", "fork_up", "hit", "settings", "replays")


def physics(f):
    r = np.random.default_rng([62130000, f, 41])
    r.uniform(0.015, 0.12)
    loads = (0.0, r.uniform(0.015, 0.065), r.uniform(0.065, 0.12))
    refs = (
        (18, 1.0, 0.85),
        (1000 * r.uniform(0.026, 0.043), 1.0, r.uniform(0.65, 1.0)),
        (1000 * r.uniform(0.046, 0.065), 1.0, r.uniform(0.5, 0.8)),
    )
    return loads, refs, r.uniform(0.088, 0.207), r.uniform(6.9, 7.8)


def validate(z, f):
    assert int(z["id"]) == f
    shape = (3, 2, 12)
    for k, s in [
        ("xy", (8, 2)),
        ("upright", (8,)),
        ("bit_input", (2, 60)),
        ("fork_xy", (2, 8, 2)),
        ("fork_up", (2, 8)),
        ("hit", (8,)),
    ]:
        assert z[k].shape == shape + s and np.isfinite(z[k]).all(), k
    assert (z["hit"] >= 1).all() and (z["hit"] <= 81).all()
    np.testing.assert_array_equal(z["settings"], physics(f)[2:])
    for i, a in enumerate(ARMS):
        np.testing.assert_array_equal(z["xy"][..., a, :], z["fork_xy"][..., i, a, :])
        np.testing.assert_array_equal(z["upright"][..., a], z["fork_up"][..., i, a])
    assert z["replays"] == (72 if f in (256, 271, 320, 351) else 0)


def pack(src, out):
    out.mkdir(exist_ok=True, parents=True)
    for i in range(0, len(FAMILIES), 8):
        rows = []
        for f in FAMILIES[i : i + 8]:
            with np.load(src / f"{f}.npz") as raw:
                row = {k: raw[k] for k in FIELDS}
            validate(row, f)
            rows.append(row)
        np.savez_compressed(
            out / f"bank-{i:02}.npz", **{k: np.stack([r[k] for r in rows]) for k in FIELDS}
        )


def bank(src):
    blocks = []
    for i in range(0, len(FAMILIES), 8):
        with np.load(src / f"bank-{i:02}.npz") as raw:
            blocks.append(dict(raw))
    ret = {k: np.concatenate([r[k] for r in blocks]) for k in FIELDS}
    for i, f in enumerate(FAMILIES):
        validate({k: v[i] for k, v in ret.items()}, f)
    return ret


def bootstrap():
    idx = np.random.default_rng(72130001).integers(0, 32, (5000, 32))
    return np.stack([np.bincount(row, minlength=32) for row in idx]) / 32


def lower(x):
    # Simultaneous one-sided basic bootstrap, one common family resample across the full grid.
    z = x.reshape(32, -1)
    centered = bootstrap() @ (z - z.mean(0))
    return x.mean(0) - np.quantile(centered.max(axis=1), 0.95)


def key(l, k):
    t, z, mu = TILES[k]
    return dict(load_g=LOADS[l], tile=k, tau_ms=t, damping_ratio=z, friction=mu)


def save(filename, rows):
    import csv

    rows = list(rows)
    with Path(filename).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    k: f"{v:.10g}" if isinstance(v, (float, np.floating)) else v
                    for k, v in row.items()
                }
            )


def paired(arr):
    # The input starts with family, load, repeat, tile. Expose both worlds to the evaluator.
    y = arr.swapaxes(2, 3)
    return np.stack((np.broadcast_to(y[:, :, :1], y.shape), y), axis=4)
