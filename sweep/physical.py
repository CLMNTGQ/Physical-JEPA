"""Public controls on identical branches. No model is fitted in this file."""

import argparse
from pathlib import Path

import numpy as np
from common import FIT, GOALS, LOADS, RADII, TILES, bank, key, paired, save


def physical(data, out):
    xy = paired(data["xy"][FIT:].astype(float)) * 1000
    up = paired(data["upright"][FIT:])
    # family, load, tile contrast, repeat, world, action, goal
    distance = np.linalg.norm(xy[..., None, :] - GOALS, axis=-1)
    cost0 = distance.mean(4).min(-2)
    perfect = distance.min(-2).mean(4)
    gap = cost0 - perfect
    assert gap.min() > -1e-10
    x = xy[..., 0]
    effect = x[..., 0, :] - x[..., 1, :]
    rows = []
    for l, k in np.ndindex(len(LOADS), len(TILES)):
        sl = np.s_[:, l, k]
        raw = x[sl]
        y = effect[sl]

        def rms(a):
            return np.sqrt((a * a).mean())

        for radius in RADII:
            votes = (distance[sl] <= radius) & (up[sl][..., None] >= 0.5)
            unobserved = votes.mean(2).max(2)
            observed = votes.max(3).mean(2)
            assert np.all(observed >= unobserved)
            rows.append(
                dict(
                    **key(l, k),
                    radius_mm=radius,
                    reset_families=len(x),
                    rms_effect_mm=rms(y),
                    repeat_x_mm=rms(raw[:, 0] - raw[:, 1]) / np.sqrt(2),
                    repeat_effect_mm=rms(y[:, 0] - y[:, 1]) / np.sqrt(2),
                    signal_excess_mm2=(y[:, 0] * y[:, 1]).mean(),
                    mean_cost_mm=cost0[sl].mean(),
                    tile_value_mm=gap[sl].mean(),
                    oracle_without=unobserved.mean(),
                    oracle_with=observed.mean(),
                    tile_value_success=(observed - unobserved).mean(),
                    below_upright=(up[sl] < 0.5).mean(),
                )
            )
            if k == 0:
                assert not y.any() and not gap[sl].any() and np.array_equal(observed, unobserved)
    save(out / "physical.csv", rows)
    print(
        "Verified zero-effect oracle, repeats and",
        len(rows),
        "physical cells. Boundary replays",
        data["replays"].sum(),
    )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("bank", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    physical(bank(a.bank), a.out)
