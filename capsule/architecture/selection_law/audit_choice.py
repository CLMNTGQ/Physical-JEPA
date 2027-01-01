"""Separate full-coverage prediction from selective declarations."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from boundary import demix, uncertainty
from compatibility import FRESH, decision, inputs
from lock import BASE, digest
from score_law import FIELDS, metrics, pooled, verify
from worlds import LAYOUTS, attributes, clean_query, name, rotation
from writer import CHOICES, TOL, bits


def read_all(cache):
    raw = (BASE/"fresh.json").read_bytes()
    sealed = json.loads(raw)
    if ((cache/"fresh.json").read_bytes() != raw or sealed["files"] != inputs()
            or set(sealed["records"]) != set(map(name, FRESH))):
        raise ValueError("unexpected follow-up manifest")
    checked = {}
    for job in FRESH:
        with np.load(cache/(name(job)+".npz"), allow_pickle=False) as f:
            p = dict(f)
        if digest(p) != sealed["records"][name(job)]:
            raise ValueError("forged or changed panel")
        checked[job] = p
    return sha256(raw).hexdigest(), checked


def oracle(seed, law):
    order = attributes(seed)[1]
    ideal = (order == 5-law).argmax(1)
    return int(np.flatnonzero((CHOICES == ideal).all(1))[0])


def stats(data):
    allow = np.stack([r["allowed"] for r in data])
    truth = np.array([r["correct"] for r in data])
    held = allow[np.arange(len(data)), :, truth]
    unique = allow.sum(-1) == 1
    return dict(total=len(data), retained=held.sum(0).tolist(),
                unique_correct=(unique & held).sum(0).tolist(),
                unique_wrong=(unique & ~held).sum(0).tolist(),
                ambiguous=(allow.sum(-1) > 1).sum(0).tolist(),
                empty=(allow.sum(-1) == 0).sum(0).tolist(),
                pair_ball_differ=int((allow[:, 1] != allow[:, 2]).any(1).sum()))


def evaluate(p, job):
    s, _, law = job
    correct = oracle(s, law)
    a, b = int(p["ridge"]), int(p["selected"])
    out = {}
    for j, layout in enumerate(LAYOUTS):
        ids = [a, correct]+([b] if b >= 0 else [])
        pred = np.concatenate((p["full"][j:j+1], p["prediction"][j, ids]))
        y = clean_query(s, law, layout)
        val = metrics(pred @ rotation(s).T, y, law)
        out[layout] = dict(zip(("full", "ridge", "oracle", "selective"), val.tolist()))
    return dict(allowed=p["allowed"].tolist(), correct=correct, selected=b, ridge=a,
                radii=p["radii"].tolist(), scores=out)


def aggregate(rows):
    out = stats(rows)
    out["ridge_correct"] = sum(r["ridge"] == r["correct"] for r in rows)
    out["errors"] = {}
    for layout in LAYOUTS:
        out["errors"][layout] = e = {}
        for m in ("full", "ridge", "oracle", "selective"):
            v = [k["scores"][layout][m] for k in rows if m in k["scores"][layout]]
            e[m] = dict(n=len(v), means=pooled(np.array(v)[:, None, :])[0].tolist() if v else None)
    return out


def report(previous, fresh):
    fingerprint, old = verify(previous)
    new_sha, checked = read_all(fresh)
    former = {}
    for job, p in old.items():
        s, kind, eps, law = job
        if kind != "change":
            continue
        d = decision(bits(p["local"]), demix(p["views"], .5), uncertainty(.5, eps))
        np.testing.assert_array_equal(d["allowed"][0], p["eligible"])
        former[job] = dict(correct=oracle(s, law), allowed=d["allowed"].tolist(),
                           radii=d["radii"].tolist())
    retrospective = {str(e):stats([v for k, v in former.items() if k[2] == e])
                     for e in (.02, .16)}
    cases = {j:evaluate(p, j) for j, p in checked.items()}
    results = {str(c):aggregate([v for k, v in cases.items() if k[1] == c]) for c in (.5, -.5)}
    a, b = results["0.5"], results["-0.5"]
    same = []
    for (s, c, law), p in checked.items():
        if c < 0:
            continue
        other = checked[s, -c, law]
        same.append(np.array_equal(p["packets"][p["ridge"]], other["packets"][other["ridge"]]))
    checks = {}
    for layout in LAYOUTS:
        x, y = [np.array(z["errors"][layout]["ridge"]["means"]) for z in (a, b)]
        checks[layout] = bool(np.all(y[[0, 5]] <= x[[0, 5]]+TOL))
    return dict(previous=fingerprint, fresh=new_sha, metrics=FIELDS,
                tests=["collision", "half_diameter", "enclosing_ball"],
                earlier=retrospective, results=results, same_packets=int(sum(same)),
                no_increase=checks, all_true_retained=b["retained"][2] == b["total"],
                earlier_panels={name(k):v for k, v in former.items()},
                panels={name(k):v for k, v in cases.items()})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("previous", type=Path)
    cli.add_argument("fresh", type=Path)
    print(json.dumps(report(**vars(cli.parse_args())), separators=(",", ":"), allow_nan=False))
