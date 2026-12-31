"""Score immutable packet forecasts, then audit held futures through raw teachers."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from fixture import D, HELD, QUERY, SEEDS, WIDTHS, World, failure_controls
from seal import JOBS, NAMES, ROOT, SIMPLE, digest, evidence, freeze, key
from train import ARMS, DIFF, PRIMARY, model_for

DOUBLE = DIFF.numpy()
PAIRS = np.triu_indices(4, 1)
SINGLE = np.kron(np.eye(4), np.eye(4)[PAIRS[0]]-np.eye(4)[PAIRS[1]])
READOUTS = np.stack((np.eye(D)[0], (-1.)**np.arange(D)/np.sqrt(D)))
TOL = 1e-9


def verify(cache):
    raw = (ROOT/"sealed.json").read_bytes()
    if (cache/"sealed.json").read_bytes() != raw:
        raise ValueError("use the archived run")
    saved = json.loads(raw)
    if saved["files"] != freeze() or saved["controls"] != failure_controls():
        raise ValueError("training code, controls or protocol changed")
    if set(saved["jobs"]) != set(map(key, JOBS)):
        raise ValueError("incomplete experimental design")
    checked = {}
    for job in JOBS:
        record = saved["jobs"][key(job)]
        panel = evidence(*job[:2])
        if digest(vars(panel)) != record["panel"] or set(record["arms"]) != set(NAMES):
            raise ValueError("input panel changed")
        row = {}
        for arm in NAMES:
            with np.load(cache/(key(job)+"_"+arm+".npz"), allow_pickle=False) as data:
                values = dict(data)
            if digest(values) != record["arms"][arm]["digest"]:
                raise ValueError("changed forecast "+key(job)+" "+arm)
            row[arm] = values
        checked[job] = (panel, row)
    return sha256(raw).hexdigest(), checked, saved["jobs"]


def measures(pred, truth):
    if pred.shape != truth.shape or truth.shape != (2, 32, D):
        raise ValueError("two commands and two rectangles expected")
    err = (pred-truth).reshape(2, 2, 16, D)
    d, a = DOUBLE @ err, SINGLE @ err
    t = DOUBLE @ truth.reshape(err.shape)
    z = t+d
    def high(x):
        return float(np.mean(np.linalg.norm(x, axis=-1) > .1))
    return dict(block=np.linalg.norm(d, axis=-1).max(axis=(0, 2)).tolist(),
                signed_mse=float(np.mean(np.sum(a*a, axis=-1))),
                mixed_mse=float(np.mean(np.sum(d*d, axis=-1))),
                later_mse=np.mean((a @ READOUTS.T)**2, axis=(0, 1, 2)).tolist(),
                true_above=high(t), pred_above=high(z),
                wrong=int(np.sum(t[..., 0]*z[..., 0] < -1e-12)),
                unresolved=int(np.sum(abs(t[..., 0]*z[..., 0]) <= 1e-12)))


def collisions(row, edges):
    blocks = edges.reshape(2, 4, 4, 2)
    def count(k, ids):
        a = row[k][ids]
        same = (a[:, PAIRS[0]] == a[:, PAIRS[1]]).all(axis=-1)
        return same.sum(axis=1)
    b = count("body", blocks[:, :, 0, 0])
    s = count("support", blocks[:, 0, :, 1])
    return int(2*np.sum(36-(6-b)*(6-s)))


@torch.no_grad()
def raw_prediction(data, truth):
    # This pointwise oracle is for diagnostics after opening the answers only.
    if "raw_scale" not in data:
        return truth
    teacher = model_for(34001, 5).teacher
    teacher.load_state_dict({k:torch.from_numpy(data["raw_"+k]) for k in teacher.state_dict()})
    z = teacher(torch.as_tensor(truth)).numpy()
    return ((z-data["raw_offset"])/data["raw_scale"]) @ data["raw_reader"]


def evaluate(checked):
    # All records must have been checked before any label is acquired.
    if set(checked) != set(JOBS):
        raise ValueError("incomplete panel")
    records = {}
    for job in JOBS:
        panel, values = checked[job]
        y = (World(job[0]).observe(panel.query, QUERY)-panel.mean)/panel.scale
        records[key(job)] = row = {}
        for arm, data in values.items():
            r = {k:measures(data[k], y) for k in ("forecast", "refit")}
            if arm not in SIMPLE:
                r["teacher"] = measures(raw_prediction(data, y), y)
            r["collisions"] = collisions(data, panel.query)
            row[arm] = r
    return records


def aggregate(rows):
    a = np.array([r["block"] for r in rows])
    def mean(k):
        return np.mean([r[k] for r in rows], axis=0)
    return dict(worst=float(a.max(1).mean()), blocks=a.mean(0).tolist(),
                signed=float(np.sqrt(mean("signed_mse"))),
                mixed=float(np.sqrt(mean("mixed_mse"))),
                later=np.sqrt(mean("later_mse")).tolist(),
                true_above=float(mean("true_above")), pred_above=float(mean("pred_above")),
                wrong=float(mean("wrong")/144), unresolved=float(mean("unresolved")/144))


def summarise(records, sealed, layout, bits):
    keys = [key((seed, layout, bits)) for seed in SEEDS]
    table = {}
    for name in NAMES:
        rows = [records[k][name] for k in keys]
        meta = [sealed[k]["arms"][name] for k in keys]
        table[name] = m = {r:aggregate([row[r] for row in rows]) for r in ("forecast", "refit")}
        if name in ARMS:
            m["teacher"] = aggregate([row["teacher"] for row in rows])
            for t in ("initial", "final"):
                m[t] = {k:float(np.mean([m0[t][k] for m0 in meta])) for k in meta[0][t]}
        m["bytes"] = meta[0]["bytes"]
        m["collision_rate"] = float(np.mean([row["collisions"] for row in rows])/144)

    def judge(mode):
        def stats(arm):
            return table[arm][mode]
        def compare(arm):
            cand, control = stats(PRIMARY), stats(arm)
            delta = np.array([max(records[k][arm][mode]["block"])
                              -max(records[k][PRIMARY][mode]["block"]) for k in keys])
            return dict(primary=bool(cand["worst"] < control["worst"]-TOL),
                        signed=bool(cand["signed"] <= control["signed"]+TOL),
                        contexts=bool(np.all(np.array(cand["blocks"]) <=
                                             np.array(control["blocks"])+TOL)),
                        wins=int(sum(delta > TOL)), ties=int(sum(abs(delta) <= TOL)))
        comps = {n:compare(n) for n in NAMES if n != PRIMARY}
        controls = [n for n in comps if not n.startswith("project_ema")]
        best = min(controls, key=lambda a:stats(a)["worst"])
        def pass_all(n):
            return all(comps[n][k] for k in ("primary", "signed", "contexts"))
        return dict(best=best, passed=pass_all(best),
                    margin=pass_all("project_ema") and pass_all("project_ema_generic"),
                    projection=pass_all("ema_margin"), comparisons=comps)
    return dict(table=table, decisions={m:judge(m) for m in ("forecast", "refit")})


def report(cache):
    fingerprint, checked, meta = verify(cache)
    rows = evaluate(checked)
    out = {str(b):{k:summarise(rows, meta, k, b) for k in HELD} for b in WIDTHS}
    return dict(seal=fingerprint, summary=out, records=rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path)
    print(json.dumps(report(cli.parse_args().cache), separators=(",", ":"), allow_nan=False))
