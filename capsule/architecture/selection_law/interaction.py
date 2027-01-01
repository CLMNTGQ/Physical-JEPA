"""Retrospective feasibility bounds for all double changes on a complete grid."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from audit_choice import oracle, read_all
from boundary import demix, uncertainty
from score_law import verify
from worlds import name
from writer import CHOICES, bits, seal

SLACK = 1.e-8
LIMIT = 4096


def averaging(labels):
    same = np.equal.outer(labels, labels).astype(float)
    return same/same.sum(1, keepdims=True)


def residual_projector(left, right):
    """Orthogonal projection onto the complement of code-pair + row + column."""
    p, q = averaging(left), averaging(right)
    m, n = len(left), len(right)
    return (np.kron(np.eye(m)-1/m, np.eye(n)-1/n)
            - np.kron(p-1/m, q-1/n))


def bounds(y, perp, radius, limit=LIMIT):
    """Search for a feasible point or separating contrast, keeping both bounds.

    Each knot has a separate dual witness. The upper bound must cover all knots
    at once. The slightly smaller search balls help find strictly feasible points.
    A stalled search never gives a verdict on its own.
    """
    if (y.ndim != 3 or perp.shape != (y.shape[1],)*2 or not np.isfinite(y).all()
            or not np.isfinite(radius) or radius <= 0 or limit < 1):
        raise ValueError("invalid design")
    x = y
    lower, upper = 0., np.inf
    status = "unresolved"
    for it in range(1, limit+1):
        z = perp @ x
        mass = np.linalg.norm(z, axis=-1).sum(1)
        # Discard negligible dual directions instead of dividing by roundoff.
        inner = np.abs((z*y).sum((1, 2)))
        cert = np.divide(inner, mass, out=np.zeros_like(mass), where=mass > 1e-7)
        lower = max(lower, float(cert.max()))
        r = (x-z)-y
        norm = np.linalg.norm(r, axis=-1, keepdims=True)
        upper = min(upper, float(norm.max()))
        if lower > upper+SLACK:
            raise ArithmeticError("inverted distance bounds")
        if lower > radius+SLACK:
            status = "infeasible"
            break
        if upper < radius-SLACK:
            status = "feasible"
            break
        target = radius*(1-1.e-4)
        x = y+r*(target/np.maximum(target, norm))
    return dict(status=status, lower=lower, upper=upper, iterations=it)


def identify(x, y, radius):
    records = []
    for a, b in CHOICES:
        perp = residual_projector(seal(x[0], a), seal(x[1], b))
        records.append(bounds(y, perp, radius))
    return records


def inspect(row, kind, gain, eps, seed, law):
    x = bits(row["local" if kind == "original" else "histories"])
    y = demix(row["views"], gain)
    delta = uncertainty(gain, eps)
    entries = identify(x, y, delta)
    admitted = [i for i, d in enumerate(entries) if d["status"] == "feasible"]
    unresolved = [i for i, d in enumerate(entries) if d["status"] == "unresolved"]
    # Reconcile the independent tests only after the new search.
    from compatibility import decision
    weak, _, strong = decision(x, y, delta)["allowed"]
    if not weak[admitted].all() or any(strong[i] and i not in admitted+unresolved
                                      for i in range(len(entries))):
        raise ArithmeticError("violated nesting")
    exact = oracle(seed, law)
    if unresolved:
        status = "unresolved"
    elif len(admitted) == 1:
        status = "unique_correct" if exact in admitted else "unique_wrong"
    else:
        status = "ambiguous" if admitted else "empty"
    return dict(delta=delta, status=status, feasible=admitted, unresolved=unresolved,
                weak=np.flatnonzero(weak).tolist(), strong=np.flatnonzero(strong).tolist(),
                planted=exact, entries=entries)


def summarize(rows):
    states = ("unique_correct", "unique_wrong", "ambiguous", "empty", "unresolved")
    counts = {k:sum(r["status"] == k for r in rows) for k in states}
    counts["planted_feasible"] = sum(r["planted"] in r["feasible"] for r in rows)
    counts["feasible_counts"] = [len(r["feasible"]) for r in rows]
    counts["weak_removed"] = sum(len(set(r["weak"])-set(r["feasible"]+r["unresolved"]))
                                 for r in rows)
    counts["max_updates"] = max(v["iterations"] for r in rows for v in r["entries"])
    for kind in ("feasible", "infeasible"):
        gap = [(r["delta"]-v["upper"] if kind == "feasible" else v["lower"]-r["delta"])
               for r in rows for v in r["entries"] if v["status"] == kind]
        counts["min_margin_"+kind] = min(gap, default=None)
    return counts


def report(previous, fresh):
    old_sha, original = verify(previous)
    new_sha, extra = read_all(fresh)
    panels, summary = {}, {}
    for kind, eps, gain in (("original", .02, .5), ("original", .16, .5),
                            ("fresh", .16, .5), ("fresh", .16, -.5)):
        group = name((kind, eps, gain))
        if kind == "original":
            data = [(j, p) for j, p in original.items() if j[1:3] == ("change", eps)]
        else:
            data = [(j, p) for j, p in extra.items() if j[1] == gain]
        if len(data) != 12:
            raise ValueError("missing calibration panel")
        panels[group] = {name(j):inspect(p, kind, gain, eps, j[0], j[-1]) for j, p in data}
        summary[group] = summarize(list(panels[group].values()))
    return dict(previous=old_sha, fresh=new_sha, slack=SLACK, max_iterations=LIMIT,
                summary=summary, panels=panels)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("previous", type=Path)
    cli.add_argument("fresh", type=Path)
    print(json.dumps(report(**vars(cli.parse_args())), separators=(",", ":"), allow_nan=False))
