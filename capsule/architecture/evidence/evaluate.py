"""Rebuild sealed predictions first, then reveal held means. Run from this directory."""
from hashlib import sha256
import json

import numpy as np

from certificate import EPS, declare
from design import COMMANDS, KNOTS, OBS, contrasts, fit, panel
from predict import HERE, METRICS, PLAN, collect, prepare, rows
from systems import LAWS, SEEDS, make_world

TOL = 1e-8


def compare(truth, predicted, center, width, choices):
    count = lambda x: int(np.count_nonzero(x))
    true_sign = np.sign(truth)
    n = len(truth)
    losses = {name: float(np.mean((truth-p)**2)) for name, p in predicted.items()}
    plain = np.sign(predicted["full"])
    return dict(n=n, positive=count(choices > 0), negative=count(choices < 0),
                abstained=count(choices == 0), wrong=count((choices != 0) & (choices != true_sign)),
                misses=count(np.abs(center-truth) > width+TOL),
                unchecked_wrong=count((plain != 0) & (plain != true_sign)),
                max_radius=float(width.max()), mean_radius=float(np.mean(width)),
                mean_squared=losses)


def assess(forecast, truth):
    results = {}
    for key, double in METRICS.items():
        t = contrasts(truth, double)
        preds = {k: contrasts(v, double) for k, v in forecast.predicted.items()}
        s = compare(t, preds, *forecast.intervals[key], forecast.signed_choices[key])
        value = s["mean_squared"]["quadratic"]-s["mean_squared"]["selected"]
        c, w = forecast.gains[key]
        pick = int(declare(c, w)) if forecast.accepted else 0
        actual = int(declare(value, 0.))
        s["gain"] = dict(actual=value, prediction=pick, outcome=actual,
                         outside=bool(abs(value-c) > w+TOL),
                         wrong=bool(pick and pick != actual))
        results[key] = s
    return results


def pool(rows):
    out = {}
    for name in METRICS:
        items = [r["scores"][name] for r in rows]
        m = {key: sum(x[key] for x in items)
             for key in ("n", "positive", "negative", "abstained", "wrong", "misses", "unchecked_wrong")}
        m["coverage"] = 1-m["abstained"]/m["n"]
        m["max_radius"] = max(x["max_radius"] for x in items)
        m["mean_radius"] = float(np.mean([x["mean_radius"] for x in items]))
        m["rmse"] = {k: float(np.sqrt(np.mean([s["mean_squared"][k] for s in items])))
                     for k in items[0]["mean_squared"]}
        gains = [x["gain"] for x in items]
        counts = lambda field: {k: sum(g[field] == v for g in gains)
                                for k, v in (("positive", 1), ("zero", 0), ("negative", -1))}
        m["gain"] = dict(decisions=counts("prediction"), outcomes=counts("outcome"),
                         wrong=sum(g["wrong"] for g in gains), misses=sum(g["outside"] for g in gains))
        out[name] = m
    return out


def evaluate():
    raw = (HERE/"sealed.json").read_bytes()
    manifest = json.loads(raw)
    if sha256((HERE/"PROTOCOL.md").read_bytes()).hexdigest() != manifest["protocol"]:
        raise ValueError("protocol changed")
    d = panel()
    for key, entry in d.items():
        np.testing.assert_array_equal(entry, manifest["design"][key])
    records = manifest["records"]
    scored, outside = [], None
    for seed in SEEDS:
        reference = make_world(seed, "local").read(OBS, KNOTS)
        readers = fit(reference)
        for law in LAWS:
            read = make_world(seed, law).read
            np.testing.assert_allclose(read(OBS, KNOTS), reference, atol=1e-12, rtol=0.)
            batch = {}
            for plan in PLAN:
                f = prepare(readers, d, plan, *collect(read, d, plan))
                saved = records[len(scored)+len(batch)]
                if ((seed, law, plan) != (saved["seed"], saved["law"], saved["plan"])
                        or f.digest() != saved["payload"]):
                    raise ValueError("sealed prediction mismatch")
                batch[plan] = f
            # This is the first call for any scored pair in this world.
            truth = read(d["score"], COMMANDS)
            for plan, f in batch.items():
                scores = assess(f, truth)
                scored.append(dict(seed=seed, law=law, plan=plan, rank=f.region.rank,
                                   passed_checks=f.accepted, scores=scores))
            if outside is None:
                # A pure held-pair perturbation leaves every check untouched. It swaps
                # the two means of one signed query at both scored commands.
                changed = truth.copy()
                changed[:, :2] = truth[:, [1, 0]]
                target = contrasts(changed)
                k = 0
                f = batch["nine"]
                outside = dict(seed=seed, law=law, plan="nine", checks_unchanged=f.accepted,
                               query_index=k, original=float(contrasts(truth)[k]),
                               perturbed=float(target[k]), decision=int(f.signed_choices["signed"][k]),
                               wrong=bool(f.signed_choices["signed"][k]*target[k] < 0))
    if len(scored) != len(records):
        raise ValueError("unscored records")
    totals = {p: pool([s for s in scored if s["plan"] == p]) for p in PLAN}
    laws = {k: {p: pool([s for s in scored if s["plan"] == p and s["law"] == k])
                for p in PLAN} for k in LAWS}
    return dict(seal_sha256=sha256(raw).hexdigest(),
                budget={p: int(1536+len(rows(d, p))+8) for p in PLAN},
                passed_checks=sum(x["passed_checks"] for x in scored), totals=totals, laws=laws,
                outside_family=outside, records=scored)


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2, allow_nan=False))
