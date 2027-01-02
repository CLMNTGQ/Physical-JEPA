"""Verify every record before revealing held signals and the weakest direction."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from lock import ROOT, ARMS, digest, files
from worlds import JOBS, QUERIES, law, name, rotation
from writer import BASIS, GROUP, TOL

LAYOUTS = ("complete", "separate", "shared")


def verify(cache):
    raw = (ROOT/"forecasts.json").read_bytes()
    saved = json.loads(raw)
    if ((cache/"forecasts.json").read_bytes() != raw or saved["files"] != files()
            or list(ARMS) != saved["arms"] or set(map(name, JOBS)) != set(saved["records"])):
        raise ValueError("unexpected forecast manifest")
    checked = {}
    for job in JOBS:
        with np.load(cache/(name(job)+".npz"), allow_pickle=False) as f:
            a = dict(f)
        if digest(a) != saved["records"][name(job)]:
            raise ValueError("altered forecasts")
        checked[job] = a
    return sha256(raw).hexdigest(), checked


def truth(seed, new):
    # Independent parity evaluation and action law, with no training offsets.
    masks = BASIS[law(seed)]
    if seed == 37100:
        masks = masks[:, ::-1]
    x, u = [np.array([[bin(i & m).count("1") % 2 for m in cols] for i in rows])
            for cols, rows in zip(masks, new)]
    scale = np.array([[1.65, 1.35, .55], [1.55, 1.45, .65]])
    if tuple(QUERIES) != (-.5, .5):
        raise ValueError("unexpected commands")
    return np.pad(scale[:, None, None]*x[None, :, None]*u[None, None, :],
                  ((0, 0), (0, 0), (0, 0), (0, 5)))


def blocks(layout):
    if layout == "complete":
        return [(slice(None), slice(None))]
    if layout not in LAYOUTS:
        raise ValueError(layout)
    left, right = slice(0, 4), slice(4, 8)
    return [(left, left), (left if layout == "shared" else right, right)]


def metrics(pred, true, layout):
    worst, rare, sse, count = [], [], 0., 0
    err_max, sup_max, lost, total = 0., 0., 0, 0
    for a, b in blocks(layout):
        t = true[:, a, b]
        y = pred[:, a, b]
        i, j = np.triu_indices(t.shape[1], 1)
        error = y-t
        support = error[:, :, i]-error[:, :, j]
        changes = support[:, i]-support[:, j]
        target = t[:, :, i, 2]-t[:, :, j, 2]
        weak = target[:, i]-target[:, j]
        use = abs(weak) > .25
        total += int(np.count_nonzero(use))
        if np.any(use):
            rare.append(float(abs(changes[..., 2][use]).max()))
            lost += int(np.sum((1+changes[..., 2][use]/weak[use]) < .5))
        sse += float(np.sum(support**2))
        count += int(np.prod(support.shape[:-1]))
        worst.append(float(np.linalg.norm(changes, axis=-1).max()))
        err_max = max(err_max, float(np.linalg.norm(error, axis=-1).max()))
        sup_max = max(sup_max, float(np.linalg.norm(support, axis=-1).max()))
    return dict(maximum=max(worst), blocks=worst, support_rmse=(sse/count)**.5,
                support_max=sup_max, response_max=err_max, weak_max=max(rare, default=None),
                lost=lost, nonzero=total)


def evaluate(job, a):
    seed, eps = job
    oracle = law(seed)
    held = a["held"]
    y = truth(seed, held)
    choices, scores = {}, {}
    for method in ARMS:
        sel = a["choice_"+method]
        choices[method] = dict(masks=BASIS[sel].tolist(), exact=bool(np.all(sel == oracle)),
                               grouping=bool(np.all(GROUP[sel] == GROUP[oracle])))
        pred = a["forecast_"+method] @ rotation(seed).T
        scores[method] = {view:metrics(pred, y, view) for view in LAYOUTS}
    full = scores["primary"]["complete"]
    bound = a["bounds"]
    relevant = choices["primary"]["exact"] and np.all(bound >= 0)
    error = np.array([full[k] for k in ("response_max", "support_max", "maximum")])
    known_groups = a["covered"]
    pc = a["packet_table"]
    missing = ~(known_groups[0, pc[0]][:, None] & known_groups[1, pc[1]][None, :])
    return dict(seed=seed, eps=eps, design=a["train"].tolist(),
                pilot_choices=a["pilot_allowed"].sum(1).tolist(),
                grouping_correct=bool(np.all(GROUP[oracle] == a["group"])),
                choices=choices, target_retained=bool(a["eligible"][np.arange(2), oracle].all()),
                candidates=a["eligible"].sum(1).tolist(), unique=bool(a["unique"]),
                certified=bool(a["certified"]), bounds=bound.tolist(),
                checked=bool(relevant), violation=bool(relevant and np.any(error > bound+TOL)),
                missing_table_pairs=int(missing.sum()), scores=scores)


def pool(metrics):
    n = sum(m["nonzero"] for m in metrics)
    lost = sum(m["lost"] for m in metrics)
    weak = [m["weak_max"] for m in metrics if m["weak_max"] is not None]
    means = {k:np.mean([m[k] for m in metrics], axis=0).tolist()
             for k in ("maximum", "blocks", "support_max", "response_max")}
    return dict(means, support_rmse=float(np.sqrt(np.mean([m["support_rmse"]**2 for m in metrics]))),
                weak_max=float(np.mean(weak)) if weak else None, weak_panels=len(weak),
                lost=lost, nonzero=n, lost_fraction=lost/n if n else None)


def aggregate(rows):
    results = {}
    for m in ARMS:
        grouped = [r["choices"][m] for r in rows]
        results[m] = dict(exact=sum(v["exact"] for v in grouped),
                          groups=sum(v["grouping"] for v in grouped),
                          scores={k:pool([r["scores"][m][k] for r in rows]) for k in LAYOUTS})
    totals = {k:sum(r[k] for r in rows) for k in
              ("grouping_correct", "target_retained", "unique", "certified", "checked", "violation")}
    wrong = sum(r["certified"] and not r["choices"]["primary"]["exact"] for r in rows)
    return dict(totals, panels=len(rows), false_certificates=wrong,
                abstained=len(rows)-totals["certified"], methods=results)


def report(cache):
    ref, checked = verify(cache)
    panels = {name(job):evaluate(job, a) for job, a in checked.items()}
    keys = sorted(set(k[1] for k in JOBS))
    summary = {str(e):aggregate([r for r in panels.values() if r["eps"] == e]) for e in keys}
    ok = all(r["choices"]["primary"]["exact"] and r["grouping_correct"]
             and r["scores"]["primary"]["complete"]["maximum"] < TOL
             for r in panels.values() if r["eps"] == 0)
    return dict(manifest=ref, clean_pass=ok, summary=summary, panels=panels)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path)
    print(json.dumps(report(cli.parse_args().cache), separators=(",", ":"), allow_nan=False))
