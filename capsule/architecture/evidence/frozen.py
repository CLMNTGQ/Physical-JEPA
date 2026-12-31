"""Exact sign ranges of a known predictor on its finite grid. No sensor claims."""
import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

from design import BODY, COMMANDS, KNOTS, OBS, ROWS, SUPPORT, Z, panel
from certificate import EPS

HERE = Path(__file__).parent
sys.path.append(str(HERE.parents[1]))
from demo import codec, layer, silu

RADII = (.5, 1., 2.)


def packet(z):
    if z.shape[-1] != 5 or not np.isin(z, (-1, 1)).all():
        raise ValueError("expected five signs")
    return np.packbits(z > 0, bitorder="little", axis=-1)[..., 0]


def complete(message, role):
    """Expand only transmitted bits, one row per possible omitted sign."""
    m = np.asarray(message)
    if m.ndim != 1 or m.dtype != np.uint8 or (m >= 32).any():
        raise ValueError("use a vector of zero-padded five-bit bytes")
    z = ((m[:, None] >> np.arange(5)) & 1)*2.-1
    x = np.empty((len(m), 2, 6))
    x[:, :, :4] = z[:, None, :4]
    first = np.array([-1., 1.])
    if role == "body":
        x[:, :, 4], x[:, :, 5] = first, z[:, 4, None]
    elif role == "support":
        positive = z[:, 0, None] > 0
        x[:, :, 4] = np.where(positive, z[:, 4, None], first)
        x[:, :, 5] = np.where(positive, first, z[:, 4, None])
    else:
        raise ValueError("unknown role")
    return x


def points(p, role, radius, message):
    flat = complete(message, role).reshape(-1, 6)
    if role+"_center" in p:
        x = p[role+"_center"]+radius*flat @ p[role+"_basis"]
    else:
        c = codec(p, role)
        x = c.open(c.seal(c.mean+(flat*radius*c.sd) @ c.axes))
    return x.reshape(len(message), 2, -1)


def cells(p, radius, body, support, q):
    """One 2 by 2 table per packet pair, shared model evaluation in float64."""
    if len(body) != len(support) or q < -1 or q > 1 or not np.isfinite(q):
        raise ValueError("need a shared command and aligned packets")
    x = np.repeat(points(p, "body", radius, body), 2, axis=1)
    y = np.tile(points(p, "support", radius, support), (1, 2, 1))
    u = np.concatenate((x, y, np.full((len(x), 4, 1), q)), axis=2).reshape(len(x)*4, -1)
    a = silu(layer(u, p, "predictor.0"))
    b = silu(layer(a, p, "predictor.2"))
    z = layer(b, p, "predictor.4")
    return (z @ p["reader"][:, 9]+p["intercept"][9]).reshape(len(body), 2, 2)


def assignment_table(a, b, c=None, d=None):
    """Leading axis is query. Last axes enumerate body choices then support choices.

    For a double change, cells (a,b) share a body and (a,c) share a support.
    """
    if (c is None) != (d is None):
        raise ValueError("a second body needs both of its support responses")
    left = a[:, :, :, None]-b[:, :, None, :]
    if c is None:
        return left.reshape(len(a), 2, 4)
    right = c[:, :, :, None]-d[:, :, None, :]
    return (left[:, :, None]-right[:, None]).reshape(len(a), 4, 4)


def contrast_cells(x, double):
    """Score only the two rectangles, retaining the shared objects."""
    t = x.reshape(2, 16, 8, 2, 2)
    a, b = t[:, :, SUPPORT[:, 0]], t[:, :, SUPPORT[:, 1]]
    parts = (a, b) if not double else (a[:, BODY[:, 0]], b[:, BODY[:, 0]],
                                       a[:, BODY[:, 1]], b[:, BODY[:, 1]])
    return tuple(z.reshape(-1, 2, 2) for z in parts)


def report(lo, hi, assignments, axes):
    pos, neg = lo > EPS, hi < -EPS
    if np.any(lo > hi):
        raise ArithmeticError("invalid interval")
    # Compare each declaration with every compatible assignment.
    wrong = (np.expand_dims(pos, axes) & (assignments <= EPS) |
             np.expand_dims(neg, axes) & (assignments >= -EPS))
    n = lo.size
    return dict(n=n, positive=int(pos.sum()), negative=int(neg.sum()),
                abstentions=int((~(pos | neg)).sum()), coverage=float((pos | neg).mean()),
                width=float(np.mean(hi-lo)), wrong_assignments=int(wrong.sum()))


def measures(x, double):
    parts = contrast_cells(x, double)
    z = assignment_table(*parts)
    lo, hi = z.min((1, 2)), z.max((1, 2))
    independent_lo = np.zeros(len(z))
    independent_hi = independent_lo.copy()
    for sign, a in zip((1, -1, -1, 1), parts):
        independent_lo += (sign*a).min((1, 2))
        independent_hi += (sign*a).max((1, 2))
    if (lo < independent_lo-1e-10).any() or (hi > independent_hi+1e-10).any():
        raise ArithmeticError("independent intervals must contain shared intervals")
    return dict(separate=report(independent_lo, independent_hi, z, (1, 2)),
                shared=report(lo, hi, z, (1, 2)),
                reveal_body=report(z.min(2), z.max(2), z, 2),
                reveal_support=report(z.min(1), z.max(1), z, 1))


def observed_only(p, radius, encoded):
    means = np.array([cells(p, radius, encoded[OBS[:, 0]], encoded[OBS[:, 1]], q).mean((1, 2))
                      for q in KNOTS])
    residual = means-(means @ ROWS/len(ROWS)) @ ROWS.T
    return dict(rmse=float(np.sqrt(np.mean(residual**2))), maximum=float(np.abs(residual).max()),
                admissible=bool(np.abs(residual).max() <= 1e-8))


def pool(rows):
    results = {}
    for kind in ("signed", "double"):
        results[kind] = {}
        for arm in rows[0][kind]:
            all_rows = [r[kind][arm] for r in rows]
            d = {k: sum(row[k] for row in all_rows)
                 for k in ("n", "positive", "negative", "abstentions", "wrong_assignments")}
            d["coverage"] = 1-d["abstentions"]/d["n"]
            d["width"] = sum(row["n"]*row["width"] for row in all_rows)/d["n"]
            results[kind][arm] = d
    return results


def per_model(p):
    code = packet(Z)
    score = panel()["score"]
    checks, rows = [], []
    for r in RADII:
        checks.append(dict(radius=r, **observed_only(p, r, code)))
        for q in COMMANDS:
            t = cells(p, r, code[score[:, 0]], code[score[:, 1]], q)
            rows.append(dict(radius=r, command=q, signed=measures(t, False), double=measures(t, True)))
    return dict(degree_checks=checks, pooled=pool(rows), cells=rows)


def archive(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def run(cache=None):
    report_data = dict(protocol=sha256((HERE/"FROZEN.md").read_bytes()).hexdigest(),
                       pilot=per_model(archive(HERE.parents[1]/"shared.npz")))
    if cache is not None:
        registry = (HERE.parent/"reuse"/"registry.json").read_bytes()
        if (cache/"registry.json").read_bytes() != registry:
            raise ValueError("metadata changed")
        fits, pooled = [], []
        for record in json.loads(registry)["fits"]:
            if record["name"] != "interventions":
                continue
            path = cache/("interventions_"+str(record["seed"])+".npz")
            if sha256(path.read_bytes()).hexdigest() != record["inputs"]:
                raise ValueError("cache changed")
            row = dict(seed=record["seed"], **per_model(archive(path)))
            fits.append(row)
            if row["seed"] != 1801:
                pooled.extend(row["cells"])
        if len(pooled) != 30:
            raise ValueError("expected five further fits")
        report_data.update(fits=fits, transfer=pool(pooled))
    return report_data


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path)
    print(json.dumps(run(cli.parse_args().cache), indent=2, allow_nan=False))
