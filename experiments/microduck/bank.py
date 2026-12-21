"""Generate new, disjoint MuJoCo families with identical-reset material twins."""

import hashlib
import time
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from simulator import COMMANDS, PAD, SAMPLE, TICKS, Duck

TRAIN, CAL, DEV = slice(0, 256), slice(256, 320), slice(320, 448)
SIZE = DEV.stop
# The last three observations repeat path A with different actuator-delay seeds.
EDGES = [
    (0, r) if i == 0 else (r, r) if i == 1 else (r, 0) for r in (1, 2, 3) for i in range(3)
] + [(1, 2), (2, 3), (0, 1), (1, 1), (1, 0)]
TARGET = len(EDGES)
assert (0, 0) not in EDGES


# Only edges on the target tile and query branches change with the twin.
def available(i):
    if i == TARGET:
        return range(len(COMMANDS))
    if i in (9, 10, 11, 12, 13):
        return (5, 2)
    if EDGES[i][1] == 0:
        return (5, 0, 1, 2)
    return (5, 0, 2)


KEYS = [
    (i, w, a)
    for i, edge in enumerate(EDGES + [(0, 0)])
    for w in ((0, 1) if edge[1] == 0 else (-1,))
    for a in available(i)
]
INDEX = {key: i for i, key in enumerate(KEYS)}


def settings(f):
    r = np.random.default_rng([62130000, f, 41])
    return (
        np.array([r.uniform(0.015, 0.12), 0.0, r.uniform(0.015, 0.065), r.uniform(0.065, 0.12)]),
        np.array(
            [
                PAD[0],
                (0.018, 0.85),
                (r.uniform(0.026, 0.043), r.uniform(0.65, 1.0)),
                (r.uniform(0.046, 0.065), r.uniform(0.5, 0.8)),
            ]
        ),
        r.uniform(0.088, 0.207),
        r.uniform(6.9, 7.8),
    )


def launch(robot, f, i):
    loads, refs, distance, voltage = settings(f)
    body, support = EDGES[i] if i != TARGET else (0, 0)
    assert all(not np.array_equal(a, b) for a in refs[1:] for b in PAD)
    assert len(set(loads)) == 4
    snap = robot.reset(62130000 + 100 * f + i, loads[body], distance, voltage)
    return snap, refs[support]


def family(robot, f):
    logs = []
    states = []

    def record(sim, t):
        if t % 10 == 0:
            states.append(sim.d.qpos.copy())

    for i in range(TARGET + 1):
        snap, tile = launch(robot, f, i)
        for edge, w, cmd in KEYS:
            if edge == i:
                logs.append(robot.run(snap, PAD[w] if w >= 0 else tile, cmd, record))
    seq, hit, up = zip(*logs, strict=True)
    data = {
        "family": np.array(f),
        "traces": np.stack(seq),
        "hit": np.array(hit, dtype=np.int16),
        "up": np.array(up),
        "state": np.stack(states).reshape(len(KEYS), len(SAMPLE), -1),
    }
    validate(data)
    return data


def validate(data):
    q, hit, up, state = (data[k] for k in ("traces", "hit", "up", "state"))
    assert q.shape == (len(KEYS), 8, 26) and state.shape == (len(KEYS), 8, 22)
    assert np.isfinite(q).all() and np.isfinite(up).all() and np.isfinite(state).all()
    for (i, w, a), j in INDEX.items():
        if w == 0:
            k = INDEX[i, 1, a]
            assert hit[j] == hit[k]
            before = SAMPLE + 1 < hit[j]
            np.testing.assert_array_equal(q[j, before], q[k, before])
            np.testing.assert_array_equal(state[j, before], state[k, before])
            if hit[j] > TICKS:
                assert np.array_equal(q[j], q[k])
    return hashlib.sha256(b"".join(data[k].tobytes() for k in sorted(data.keys()))).hexdigest()


def init(assets):
    global bench
    bench = Duck(assets)


def collect(job):
    f, path = job
    target = path / f"{f:04d}.npz"
    if target.exists():
        with np.load(target) as old:
            assert int(old["family"]) == f
            return validate(old)
    data = family(bench, f)
    tmp = target.with_suffix(".partial.npz")
    np.savez_compressed(tmp, **data)
    tmp.replace(target)
    return validate(data)


def run(assets, path, jobs, start, stop):
    if not __debug__:
        raise RuntimeError("Assertions required")
    assert 0 <= start < stop <= SIZE
    path.mkdir(parents=True, exist_ok=True)
    t = time.monotonic()
    print("Branches per family", len(KEYS), flush=True)
    with ProcessPoolExecutor(jobs, initializer=init, initargs=(assets,)) as pool:
        for i, checksum in enumerate(pool.map(collect, [(j, path) for j in range(start, stop)])):
            if (i + 1) % 16 == 0 or i in (0, stop - start - 1):
                print(
                    "Families complete",
                    i + 1,
                    "seconds",
                    round(time.monotonic() - t, 1),
                    checksum,
                    flush=True,
                )


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--bank", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=5)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int, default=SIZE)
    a = p.parse_args()
    run(a.assets, a.bank, a.jobs, a.start, a.stop)
