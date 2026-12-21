"""Join the two independent studies on the declared grid. Never select a goal."""

import argparse
import csv
from itertools import product
from pathlib import Path

from common import FEES, LOADS, RADII, TILES, save


def read(path):
    with open(path) as file:
        return list(csv.DictReader(file))


def coord(r):
    l, k = LOADS.index(float(r["load_g"])), int(r["tile"])
    assert TILES[k] == tuple(float(r[i]) for i in ("tau_ms", "damping_ratio", "friction"))
    return l, k


def yes(x):
    return float(x) > 1e-10


def join(src, out):
    base = {(coord(r), int(r["radius_mm"])): r for r in read(src / "physical.csv")}
    scores = {(coord(r), r["model"]): r for r in read(src / "models.csv") if r["actions"] == "all"}
    names = ("ridge", "sensor", "jepa", "paired_jepa", "fixed_teacher", "direct_xy")
    assert len(base) == 144 and len(scores) == 36 * (len(names) + 1)
    decisions = read(src / "frontier.csv")
    seen = set()
    rows = []
    for d in decisions:
        loc = coord(d)
        radius = int(d["radius_mm"])
        fee = float(d["fee"])
        seen.add((*loc, radius, fee))
        p = base[loc, radius]
        assert abs(float(scores[loc, "zero"]["rmse_mm"]) - float(p["rms_effect_mm"])) < 1e-7
        row = {
            k: d[k]
            for k in ("load_g", "tile", "tau_ms", "damping_ratio", "friction", "radius_mm", "fee")
        }
        for k in ("rms_effect_mm", "repeat_effect_mm", "tile_value_mm", "tile_value_success"):
            row[k] = p[k]
        for k in (
            "break_even",
            "hat_delta",
            "delta",
            "delta_lower",
            "I_probe",
            "I_excess",
            "I_lower",
            "vs_fixed",
            "vs_fixed_lower",
        ):
            row[k] = d[k]
        viable = all(yes(d[k]) for k in ("delta", "I_excess", "vs_fixed"))
        supported = all(yes(d[k]) for k in ("delta_lower", "I_lower", "vs_fixed_lower"))
        row["decision_candidate"] = int(viable)
        row["decision_supported"] = int(supported)
        for name in names:
            s = scores[loc, name]
            for control in ("zero", "ridge"):
                win = yes(s[control + "_minus_model_mm2"])
                clear = yes(s[control + "_lower_mm2"])
                row[name + "_beats_" + control] = int(win)
                row[name + "_supported_" + control] = int(clear)
            row[name + "_joint"] = int(viable and row[name + "_beats_zero"])
            row[name + "_joint_ridge"] = row[name + "_joint"] * row[name + "_beats_ridge"]
            row[name + "_joint_supported"] = int(supported and row[name + "_supported_zero"])
            row[name + "_joint_ridge_supported"] = (
                row[name + "_joint_supported"] * row[name + "_supported_ridge"]
            )
        rows.append(row)
    assert len(seen) == len(rows) == 576 and seen == set(product(range(3), range(12), RADII, FEES))
    save(out / "joint.csv", rows)
    summary = []
    for fee, radius in product(FEES, RADII):
        subset = [r for r in rows if float(r["fee"]) == fee and int(r["radius_mm"]) == radius]
        assert len(subset) == 36
        row = dict(fee=fee, radius_mm=radius, cells=len(subset))
        for field in (
            "break_even",
            "delta",
            "delta_lower",
            "I_probe",
            "I_excess",
            "I_lower",
            "vs_fixed",
            "vs_fixed_lower",
        ):
            row[field + "_mean"] = sum(float(r[field]) for r in subset) / len(subset)
            row[field + "_positive"] = sum(yes(r[field]) for r in subset)
        for field in (
            "decision_candidate",
            "decision_supported",
            "sensor_joint",
            "paired_jepa_joint",
            "paired_jepa_joint_ridge",
            "paired_jepa_joint_supported",
            "paired_jepa_joint_ridge_supported",
        ):
            row[field] = sum(r[field] for r in subset)
        summary.append(row)
    save(out / "joint_counts.csv", summary)
    print(
        "Joint rows", len(rows), "paired JEPA candidates", sum(r["paired_jepa_joint"] for r in rows)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("results", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    join(a.results, a.out)
