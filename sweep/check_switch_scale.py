"""Recompute all sensor-80 scores and check calibration splits using only the CSVs."""
import csv
from collections import defaultdict
from math import isclose, sqrt
from pathlib import Path
import sys


def check(directory):
    def read(file):
        with (directory / (file+".csv")).open() as src:
            return list(csv.DictReader(src))

    def key(row):
        return row["model"], int(row["seed"]), int(row["block"]), float(row["held_g"])

    def same(a, b):
        if not isclose(a, float(b), abs_tol=2e-8, rel_tol=2e-8):
            raise ValueError(f"{a} versus {b}")

    models = {"anchor", "repeat", "no_anchor", "zero", "turn", "direct", "variance", "full"}
    seeds = set(range(62181, 62186))
    masses = {15., 67.5, 120.}
    inner = defaultdict(list)
    for row in read("inner"):
        inner[key(row)].append(row)
    alphas = {}
    assert len(inner) == 8*5*2*3
    for ident, rows in inner.items():
        name, seed, hold, mass = ident
        assert name in models and seed in seeds and mass in masses and hold in (320, 336)
        assert len(rows) == 4
        fit_start = 656 - hold
        seen = set()
        for r in rows:
            a, b = int(r["fit_first"]), int(r["val_first"])
            u, v = float(r["fit_g"]), float(r["val_g"])
            assert {a,b} == {fit_start, fit_start+8}
            assert {u,v} == masses - {mass}
            seen.add((b,v))
        assert len(seen) == 4
        cross = sum(float(r["cross"]) for r in rows)
        power = sum(float(r["power"]) for r in rows)
        alphas[ident] = max(0., min(cross / power, 1.)) if power else 0.
    per_fit = defaultdict(dict)
    for row in read("outer"):
        name, seed, start, mass = ident = key(row)
        f = int(row["family"])
        assert start <= f < start+16
        alpha = alphas[ident]
        same(alpha, row["alpha"])
        mse = float(row["truth"]) - 2*alpha*float(row["cross"]) + alpha**2*float(row["power"])
        assert (f,mass) not in per_fit[name,seed]
        per_fit[name,seed][f,mass] = mse
    assert len(per_fit) == 40
    columns = ("rmse", "block_320", "block_336")
    result = defaultdict(list)
    for r in read("scores"):
        if r["metric"] != "sensor_80":
            continue
        vals = per_fit[r["model"],int(r["seed"])]
        assert len(vals) == 96
        for column, lo, hi in zip(columns,(320,320,336),(352,336,352),strict=True):
            terms = [v for (f,l),v in vals.items() if lo <= f < hi]
            rmse = sqrt(sum(terms) / len(terms))
            same(rmse, r[column])
            result[r["model"],column].append(rmse)
    assert len(result) == 24
    for r in read("summary"):
        if r["metric"] == "sensor_80":
            for column in columns:
                values = result.pop((r["model"],column))
                assert len(values) == 5
                same(sum(values)/len(values), r[column])
    assert not result
    print("Verified 240 scales, 40 seed scores and 8 pooled and blockwise sensor summaries.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    check(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent / "switch_scale")
