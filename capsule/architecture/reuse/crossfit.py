"""Score one-sign policies from the sealed training-only archive."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from packets import HERE
from evaluate_reuse import CONTROLS, READERS, pool, score
from prepare import inputs

ARMS = ("fixed", "with_parity", "one", "independent", "body_only", "support_only")


def read_fit(path, meta):
    p = path / (meta["name"]+"_"+str(meta["seed"])+".npz")
    raw = Path(str(p)+".json").read_bytes()
    if sha256(p.read_bytes()).hexdigest() != meta["inputs"] or sha256(raw).hexdigest() != meta["sealed"]:
        raise ValueError("archive changed")
    with np.load(p, allow_pickle=False) as data:
        params = dict(data)
    return params, inputs(params), json.loads(raw)


def assess(fits):
    """Apply the proposed first-review conditions to the already chosen one-sign class."""
    per_seed = {}
    for fit in fits:
        def passes(b):
            test = b["tests"]["one"]
            return test["passed"] and test["double_ok"]
        per_seed[fit["seed"]] = all(passes(r) for r in fit["result"]["summary"]["readers"].values())
    readers = {}
    for key in READERS:
        scores = {a: pool([t["result"]["summary"]["readers"][key]["scores"][a]
                           for t in fits]) for a in ARMS}
        readers[key] = dict(scores=scores, gains={ref: 1-scores["one"]["signed"]/scores[ref]["signed"]
                                               for ref in CONTROLS})
    clears = sum(per_seed.values()) >= 4 and all(min(x["gains"].values()) >= .05 for x in readers.values())
    return dict(passed=bool(clears), passing_seeds=[int(k) for k, v in per_seed.items() if v],
                readers=readers)


def run(path):
    meta = json.loads((path/"registry.json").read_text())
    if meta["protocol"] != sha256((HERE/"TRANSFER.md").read_bytes()).hexdigest():
        raise ValueError("protocol changed")
    if len(meta["fits"]) != 36 or meta["exact_pilot_arrays"] != 21:
        raise ValueError("missing checks")
    base = read_fit(path, meta["fits"][0])[2]
    all_fits = []
    for fit in meta["fits"]:
        p, points, record = read_fit(path, fit)
        name, seed = fit["name"], fit["seed"]
        modes = {"refit": record}
        if name == "interventions" and seed != 1801:
            modes["unchanged"] = base
        for mode, policy in modes.items():
            res = score(p, points, policy, signed_only=(name == "signed"))
            all_fits.append(dict(name=name, seed=seed, mode=mode, result=res))
    primary = {m: assess([f for f in all_fits if f["name"] == "interventions" and
                          f["seed"] != 1801 and f["mode"] == m]) for m in ("refit", "unchanged")}
    controls = {name: assess([f for f in all_fits if f["name"] == name])
                for name in sorted({f["name"] for f in all_fits}-{"interventions"})}
    for control in controls.values():
        del control["passed"]  # controls have six seeds and no promotion rule
    return all_fits, dict(primary=primary, controls=controls)


def save(path, target):
    fits, totals = run(path)
    target.mkdir(parents=True, exist_ok=True)
    (target/"transfer.json").write_text(json.dumps(totals, indent=2, allow_nan=False)+"\n")
    with (target/"transfer.csv").open("w") as file:
        w = csv.writer(file, lineterminator="\n")
        w.writerow(["model", "seed", "mode", "reader", "radius", "speed"] +
                   [a+"_"+metric for a in ARMS for metric in ("signed", "double_change")])
        for item in fits:
            for c in READERS:
                for r in item["result"]["rows"]:
                    w.writerow([item["name"], item["seed"], item["mode"], c, r["radius"], r["speed"]]
                               + [format(r[c][a][metric], ".12g")
                                  for a in ARMS for metric in ("signed", "double_change")])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    save(args.archive, args.output)
