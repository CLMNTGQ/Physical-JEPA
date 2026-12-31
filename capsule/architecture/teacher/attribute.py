"""Post hoc reader swap and privileged error floor on identical packet bytes."""
import argparse
import json
from pathlib import Path

import numpy as np

from controls import open_indices, outer
from fixture import HELD, QUERY, SEEDS, WIDTHS, World
from score import DOUBLE, aggregate, measures, verify
from seal import JOBS, NAMES, key


def pair_map(edges, b, s):
    """One column per distinct pair of messages, shared across query contexts."""
    i, j = edges.T
    _, rev = np.unique(np.column_stack((b[i], s[j])), axis=0, return_inverse=True)
    return np.eye(rev.max()+1)[rev]


def floor(truth, pred, cells, contrast):
    """Least squared cost and certified bounds in an unrestricted table class.

    Commands have separate tables. Both rectangles share each table. Held
    answers are intentionally used here and nowhere in the reader swap.
    """
    design = contrast @ cells
    proj = design @ np.linalg.pinv(design, rcond=1e-10)
    null = np.eye(len(proj))-proj
    d = contrast @ truth
    e = null @ d
    r = np.linalg.norm(e, axis=-1)
    # Rows of the null projector and the entire residual are dual witnesses.
    denom = np.abs(null).sum(1)
    row = (r/np.where(denom > 1e-9, denom, np.inf)).max()
    global_bound = ((r*r).sum(1)/np.maximum(r.sum(1), 1e-12)).max()
    lower = float(max(row, global_bound))
    oracle = float(r.max())
    residual = contrast @ pred-proj @ d
    vector = contrast @ (pred-truth)
    if np.max(abs(null @ (contrast @ pred))) > 1e-8:
        raise ValueError("the supplied predictor uses information outside its packets")
    squared = lambda t: float(np.mean(np.sum(t*t, axis=-1)))
    actual = float(np.linalg.norm(vector, axis=-1).max())
    if (abs(squared(e)+squared(residual)-squared(vector)) > 1e-8 or
            lower > oracle+1e-8 or lower > actual+1e-8):
        raise ArithmeticError("invalid error split")
    return dict(lower=lower, upper=min(oracle, actual), worst=actual,
                writer=squared(e), remainder=squared(residual), total=squared(vector),
                rank=int(round(np.trace(proj))))


def frozen(panel):
    x, u = panel.bodies[:, 0, :4], panel.supports[:, 0, :4]
    i, j = panel.observed.T
    z = outer(x[i], u[j])
    return np.linalg.solve(z.T @ z+.01*np.eye(25), z.T) @ panel.y


def decode_attributes(packet, attr):
    # This map is cached once on the observed local population. At inference
    # a packet indexes the resulting codebook, which is absent from the JEPA.
    occupied, idx = np.unique(packet, return_inverse=True)
    mapping = np.eye(len(occupied))[idx]
    table = (mapping.T @ attr)/mapping.sum(0)[:, None]
    return table[idx], len(occupied)


def swap(panel, row, weights):
    x, m = decode_attributes(open_indices(row["body"]), panel.bodies[:, 0, :4])
    u, n = decode_attributes(open_indices(row["support"]), panel.supports[:, 0, :4])
    i, j = panel.query.T
    knots = outer(x[i], u[j]) @ weights
    mix = np.column_stack((np.maximum(-QUERY, 0), 1-abs(QUERY), np.maximum(QUERY, 0)))
    return np.einsum("qk,knd->qnd", mix, knots), (m, n)


def audit(panel, rows, seed):
    kernel = frozen(panel)
    # Do all reader swaps before touching any held response in this panel.
    comparisons = {name:swap(panel, payload, kernel) for name, payload in rows.items()}
    y = (World(seed).observe(panel.query, QUERY)-panel.mean)/panel.scale
    result = {}
    for arm, payload in rows.items():
        pred, counts = comparisons[arm]
        cells = pair_map(panel.query, payload["body"], payload["support"])
        d = floor(y, payload["forecast"], cells, np.kron(np.eye(2), DOUBLE))
        metrics = measures(pred, y)
        if max(metrics["block"])+1e-8 < d["lower"]:
            raise ArithmeticError("swapped reader violates the lower bound")
        result[arm] = dict(bounds=d, messages=counts, swap=metrics)
    return result


def pooled(rows):
    a = [r["bounds"] for r in rows]
    def mean(k):
        return float(np.mean([b[k] for b in a]))
    storage = np.array([r["messages"] for r in rows])
    return dict(worst=mean("worst"), lower=mean("lower"), upper=mean("upper"),
                exact=sum(b["upper"]-b["lower"] < 1e-8 for b in a),
                writer_rmse=mean("writer")**.5, mixed_rmse=mean("total")**.5,
                writer_fraction=mean("writer")/mean("total"),
                mean_distinct=storage.mean(0).tolist(),
                injective=int(np.sum(np.all(storage == 12, axis=1))),
                swap=aggregate([r["swap"] for r in rows]))


def report(cache):
    fingerprint, checked, _ = verify(cache)
    rows = {key(j):audit(*checked[j], j[0]) for j in JOBS}
    summary = {str(b):{t:{arm:pooled([rows[key((s, t, b))][arm] for s in SEEDS])
                          for arm in NAMES} for t in HELD} for b in WIDTHS}
    return dict(seal=fingerprint, summary=summary, records=rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path)
    print(json.dumps(report(cli.parse_args().cache), separators=(",", ":"), allow_nan=False))
