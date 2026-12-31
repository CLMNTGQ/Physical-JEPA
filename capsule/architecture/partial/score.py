"""Verify the sealed forecasts, then and only then access withheld outcomes."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from geometry import (COMMANDS, END, EPS, KNOTS, TEST, TOL, contrasts, held, lerp)
from seal import forecast
from sources import HERE, Frozen, worlds
from writers import CODES, FIXED, block, error, expand, optimum


def decisions(pred, name, double, truth):
    n = truth.size
    if not pred.accepted:
        return dict(n=n, strict=0, abstained=n, wrong=0, misses=None)
    lo, hi = pred.intervals(name, double)
    u, v = CODES[list(pred.policies[name])]
    a = u[END] @ [4, 1] if double else u
    b = v[END] @ [4, 1]
    left, right = [x[:, a[:, None], b][:, held(double)] for x in (lo, hi)]
    pos, neg = left > EPS, right < -EPS
    strict = int(pos.sum()+neg.sum())
    wrong = (pos & (truth <= 0)) | (neg & (truth >= 0))
    misses = (left-truth > TOL) | (truth-right > TOL)
    return dict(n=n, strict=strict, abstained=n-strict, wrong=int(wrong.sum()),
                misses=int(misses.sum()))


def measures(truth, predicted, direction):
    residual = truth-predicted
    length = np.linalg.norm(residual, axis=-1)
    projected = residual @ direction
    return dict(worst=float(length.max()), mse=float(np.mean(length**2)),
                task_mse=float(np.mean(projected**2)),
                by_command=length.max(1).tolist())


def assess(world, p):
    # Use only scored pairs in all nonprivileged measurements. Unset cells are NaN.
    y = world.read(TEST, COMMANDS)
    true = np.full((2, 64, len(p.shift)), np.nan)
    true[:, TEST] = (y-p.shift)/p.scale
    true = true.reshape(2, 8, 8, -1)
    Z = p.region.center
    fits = {k: lerp(expand(p.values(k), policy), COMMANDS) for k, policy in p.policies.items()}
    fits["center"] = lerp(Z, COMMANDS)
    fits["zero"] = np.zeros_like(fits["center"])
    group = world.name.rsplit("_", 1)[0]
    if not isinstance(world, Frozen):
        actual = world.read(np.arange(64), KNOTS).reshape(3, 8, 8, -1)
        oracle = optimum(actual)
        fits["oracle"] = lerp(expand(block(actual, oracle.best), oracle.best), COMMANDS)
    result = {k: {} for k in fits}
    record = dict(name=world.name, family=group, accepted=p.accepted, scores=result,
                  violations={}, radius={}, observations={})
    # This reveals model misspecification, never feeds a forecast or changes the veto.
    if p.accepted:
        cell = fits["center"].reshape(2, 64, -1)[:, TEST]
        from geometry import LOADING
        r = (lerp(p.region.radii, COMMANDS)[:, None] *
             np.linalg.norm(LOADING.reshape(64, -1)[TEST], axis=-1))
        record["violations"]["cell"] = int((np.linalg.norm(true.reshape(2,64,-1)[:,TEST]-cell,
                                                            axis=-1) > r+TOL).sum())
    for double, key in ((False, "support"), (True, "interaction")):
        mask = held(double)
        t = contrasts(true, double)[:, mask]
        if not np.isfinite(t).all():
            raise ArithmeticError("score contrast outside the permitted pairs")
        record["observations"][key] = int(np.prod(t.shape[:2]))
        if p.accepted:
            r = p.region.widths(double, COMMANDS)[:, mask]
            diff = t-contrasts(fits["center"], double)[:, mask]
            record["violations"][key] = int((np.linalg.norm(diff, axis=-1) > r+TOL).sum())
            record["radius"][key] = float(r.max())
        for name, f in fits.items():
            values = contrasts(f, double)[:, mask]
            rec = measures(t, values, world.direction*p.scale)
            if name in p.policies:
                rec["signs"] = decisions(p, name, double, t @ p.direction)
            result[name][key] = rec
    # Compare predicted and realized full-table error only in the constructed family.
    if not isinstance(world, Frozen):
        widths = p.region.widths()
        record["oracle_full"] = oracle.value
        record["tau"] = float(widths.max())
        record["full"] = {}
        for name, policy in p.policies.items():
            bound = float(error(Z, policy, widths).max())
            realized = float(np.linalg.norm(contrasts(actual-expand(p.values(name), policy)),
                                             axis=-1).max())
            if realized > bound+TOL:
                raise ArithmeticError("failed in-family bound")
            record["full"][name] = dict(bound=bound, realized=realized)
    return record


def pool(rows):
    methods = sorted(set.union(*(set(r["scores"]) for r in rows)))
    result = {}
    avg = lambda v: float(np.mean(v))
    for k in methods:
        items = [r["scores"][k] for r in rows if k in r["scores"]]
        t = dict(worlds=len(items))
        for key in ("support", "interaction"):
            arm = [x[key] for x in items]
            d = dict(mean_max=avg([x["worst"] for x in arm]),
                     rmse=avg([x["mse"] for x in arm])**.5,
                     task_rmse=avg([x["task_mse"] for x in arm])**.5,
                     commands=np.mean([x["by_command"] for x in arm], axis=0).tolist())
            if "signs" in arm[0]:
                signs = [x["signs"] for x in arm]
                d["signs"] = {name:sum(s[name] for s in signs if s[name] is not None)
                              for name in signs[0]}
                d["signs"]["coverage"] = d["signs"]["strict"]/d["signs"]["n"]
            t[key] = d
        if "full" in rows[0] and k in rows[0]["full"]:
            t["full"] = {s:avg([x["full"][k][s] for x in rows]) for s in ("bound", "realized")}
        result[k] = t
    veto = sum(not x["accepted"] for x in rows)
    checks = {k:sum(r["violations"].get(k, 0) for r in rows)
              for k in ("cell","support","interaction")}
    return dict(n=len(rows), veto=veto, violations=checks, methods=result)


def gate(summary, rows):
    scores = summary["methods"]
    loss = lambda k: scores[k]["interaction"]["mean_max"]
    guard = lambda k: scores[k]["support"]["rmse"]
    best = min(list(FIXED)+["fixed"], key=loss)
    out = dict(best_fixed=best)
    for k in ("robust", "independent"):
        out[k] = {}
        for v in (best, "joint", "squared", "specialist"):
            delta = np.array([x["scores"][v]["interaction"]["worst"]-
                              x["scores"][k]["interaction"]["worst"] for x in rows])
            out[k][v] = dict(wins=int((delta > EPS).sum()), ties=int((abs(delta) <= EPS).sum()),
                              losses=int((delta < -EPS).sum()),
                              primary=loss(k) < loss(v)-EPS, guard=guard(k) <= guard(v)+EPS)
    return out


def evaluate(cache=None):
    raw = (HERE/"sealed.json").read_bytes()
    seal = json.loads(raw)
    if sha256((HERE/"PROTOCOL.md").read_bytes()).hexdigest() != seal["protocol"]:
        raise ValueError("protocol changed")
    batch = []
    for i, world in enumerate(worlds(cache)):
        pred = forecast(world)
        if json.loads(json.dumps(pred.seal(world), allow_nan=False)) != seal["records"][i]:
            raise ValueError("prediction mismatch at "+world.name)
        batch.append((world, pred))
    if len(batch) != (25 if cache is None else 43):
        raise ValueError("incomplete panel")
    records = [assess(w, p) for w, p in batch]
    family = {k:pool([r for r in records if r["family"] == k])
              for k in sorted({r["family"] for r in records})}
    synthetic = records[:24]
    total = pool(synthetic)
    if total["veto"] or sum(total["violations"].values()):
        raise ArithmeticError("failed constructed family")
    for item in total["methods"].values():
        for k in ("support", "interaction"):
            signs = item[k].get("signs")
            if signs and (signs["misses"] or signs["wrong"]):
                raise ArithmeticError("failed sign interval")
    return dict(seal=sha256(raw).hexdigest(), synthetic=total, gate=gate(total, synthetic),
                by_family=family, records=records)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path)
    print(json.dumps(evaluate(cli.parse_args().cache), separators=(",", ":"), allow_nan=False))
