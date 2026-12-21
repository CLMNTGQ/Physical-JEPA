"""Small independent replay plus read/write boundary and material tests."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from bank import DEV, INDEX, KEYS, SIZE, TARGET, family, launch, settings, validate
from memory import BUDGET, EV, PATHS, Data, history_index
from simulator import PAD, Duck


def check(root, assets):
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    assert len(KEYS) == 70
    qidx = {idx for (i, w, a), idx in INDEX.items() if i == TARGET}
    assert len(qidx) == 16
    for name in (*PATHS, *BUDGET, "medium", "blind"):
        assert qidx.isdisjoint(history_index(name)[0].flatten())
    for f in range(SIZE):
        loads, tiles, _, _ = settings(f)
        assert len(set(loads)) == 4
        assert not {tuple(t) for t in tiles[1:]} & set(PAD)
    d = Data(root / "families")
    robot = Duck(assets)
    assert np.isclose(robot.m.opt.timestep, 0.005)
    for f in (DEV.start, 0, 319, 447):
        replay = family(robot, f)
        assert validate(replay) == d.hashes[f], f
        print("Reproduced from a new reset", f, d.hashes[f], flush=True)
    snap, _ = launch(robot, DEV.start, TARGET)
    for w in (1, 0, 1):
        seq, hit, _ = robot.run(snap, PAD[w], 2)
        np.testing.assert_array_equal(seq, d.y[EV][w, 2])
        assert hit == d.h[EV][w, 2]
    h = d.history()
    d.q[:, list(qidx)] = np.nan
    np.testing.assert_array_equal(d.history(), h)
    print("All checks passed")


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True)
    args = p.parse_args()
    check(args.root, args.assets)
