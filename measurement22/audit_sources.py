"""Reconstruct the archived source packet, refine its clock and audit time prefixes."""
import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "mode_test"))
from experiment import KY, NOISE, SOURCE, design, integrate, save, source

ROLES = {"body": [0], "plate_A": [1], "plate_B": [2],
         "body_A": [0, 1], "body_B": [0, 2]}
CUTOFFS = (20, 40, 100, 500)


def clean(mode, dt):
    """Use one broadcast grid for all three off-pair references, no query trajectories."""
    m, k, tau, _ = design()
    masses = np.column_stack((m, np.ones_like(k)))
    springs = np.column_stack((np.full_like(m, 200.), k))
    times = np.column_stack((np.full_like(m, .16), tau))
    args = [v[..., None] for v in (masses, springs, times)]
    return np.stack([integrate(*args, SOURCE, mode, switch, dt) for switch in (0, 1)])


def summarize(mode, coarse, fine):
    # Axes are threshold setting, family, role, launch speed and post-launch sample.
    errors = abs(coarse - fine).max(axis=0)
    a, b = [bank[1] - bank[0] for bank in (coarse, fine)]
    for role, indices in ROLES.items():
        for v, speed in enumerate(SOURCE):
            for cutoff in CUTOFFS:
                def prefix(values):
                    return values[:, indices, v, :cutoff // 20].reshape(len(values), -1)
                peaks = [abs(prefix(diff)).max(axis=-1) for diff in (a, b)]
                # For known parameters, SD units refer to a single noisy observation
                # of a prefix under one of two Gaussian distributions.
                distance = np.linalg.norm(prefix(b), axis=-1) / NOISE
                yield dict(mode=mode, role=role, speed_m_s=speed, through_ms=cutoff,
                           families=len(distance), separated_2ms=np.count_nonzero(peaks[0]),
                           separated_1ms=np.count_nonzero(peaks[1]),
                           min_peak_2ms_mm=peaks[0].min(), min_peak_1ms_mm=peaks[1].min(),
                           max_peak_1ms_mm=peaks[1].max(), min_distance_sd=distance.min(),
                           max_path_drift_mm=prefix(errors).max(),
                           max_shift_drift_mm=abs(prefix(a) - prefix(b)).max())


def run(out):
    noise = design()[-1]
    if noise.shape != (384, 3, 2, 25) or NOISE != .05:
        raise ValueError("Source contract changed")
    np.testing.assert_array_equal(SOURCE, [.15, .50])
    rows = []
    for mode in KY:
        coarse, fine = [clean(mode, dt) for dt in (.002, .001)]
        for switch in (0, 1):
            np.testing.assert_array_equal(coarse[switch] + noise, source(mode, switch))
        rows.extend(summarize(mode, coarse, fine))
    save(out, rows)
    # Retain all rows on a failed sensitivity check.
    if any(max(r["max_shift_drift_mm"], r["max_path_drift_mm"]) >= .01 or
           r["separated_2ms"] != r["separated_1ms"] for r in rows):
        raise RuntimeError("Review numerical sensitivity before interpretation")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    run(cli.parse_args().out)
