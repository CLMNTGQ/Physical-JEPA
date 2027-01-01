"""Exact integer checks on stored calibration views. Floating point proposes only."""
from argparse import ArgumentParser
from fractions import Fraction
import json
from math import isqrt
from pathlib import Path

import numpy as np

from audit_choice import read_all
from boundary import demix, uncertainty
from interaction import LIMIT, residual_projector
from score_law import verify
from worlds import name
from writer import CHOICES, bits, seal

BASE = Path(__file__).resolve().parent
SCALE = 2**42


def integer_views(views, c, eps):
    """Return D, D*Y and D*delta, with Y evaluated from the two exact observations."""
    if abs(c) != .5 or not np.isfinite(views).all() or eps <= 0:
        raise ValueError("two finite observations with gain +/- 0.5 expected")
    pairs = [float(v).as_integer_ratio() for v in views.ravel()]
    size = max([2**48]+[q for _, q in pairs])
    v = np.array([a*(size//b) for a, b in pairs], dtype=object).reshape(views.shape)
    sign, e = int(2*c), Fraction(str(eps))
    d = size*(2-sign)*e.denominator
    return d, (2*v[1]-sign*v[0])*e.denominator, 3*size*e.numerator


def projector(left, right):
    """Verify that the integer operator annihilates exactly the intended space."""
    if len(left) != 8 or len(right) != 8:
        raise ValueError("eight profiles per role required")
    h = np.rint(64*residual_projector(left, right)).astype(np.int64)
    identity = np.eye(8, dtype=np.int64)
    labels = (8*left[:, None]+right[None, :]).ravel()
    cells = (labels[:, None] == np.unique(labels)).astype(np.int64)
    design = np.column_stack((identity.repeat(8, 0), np.tile(identity, (8, 1)), cells))
    # Row and column effects span 15 dimensions. Centered code interactions
    # contribute (a-1)(b-1) more on the full product, where a,b count groups.
    rank = 64-15-(len(set(left))-1)*(len(set(right))-1)
    if (np.max(abs(h)) > 64 or not np.array_equal(h, h.T) or np.any(h@h != 64*h)
            or np.any(h@design) or np.trace(h) != 64*rank):
        raise ArithmeticError("invalid residual projection")
    return h


def quantize(x):
    if not np.isfinite(x).all() or abs(x).max() >= 2**19:
        raise ArithmeticError("outside rounding range")
    return np.rint(SCALE*x).astype(np.int64)


def primal(h, x, d, u, t):
    """Squared norms and thresholds use arbitrary-precision Python integers."""
    if d % (64*SCALE):
        raise ArithmeticError("inexact scale")
    w = quantize(x).astype(object)
    # P = I - H. Each column of P*w lies in the required model space.
    residual = u-(64*w-h@w)*(d//(64*SCALE))
    worst = max((residual*residual).sum(-1).ravel())
    if worst < t*t:
        return dict(status="feasible", squared_margin=str(t*t-worst))
    return None


def dual(h, z, u, t):
    """One exact separating contrast is enough to exclude a candidate."""
    if not np.any(z):
        return None
    contrast = h@quantize(z/np.max(abs(z))).astype(object)
    inner = abs((contrast*u).sum())
    mass = sum(isqrt(int(v)-1)+1 if v else 0 for v in (contrast*contrast).sum(-1))
    if inner > t*mass:
        return dict(status="infeasible", separation_margin=str(inner-t*mass))
    return None


def search(h, y, radius, exact):
    """Douglas-Rachford search. Terminate only on a strict integer certificate."""
    d, u, t = exact
    perp = h/64.
    x = y
    for step in range(1, LIMIT+1):
        z = perp@x
        p = x-z
        mass = np.linalg.norm(z, axis=-1).sum(1)
        direction = abs((z*y).sum((1, 2)))/np.maximum(mass, 1e-10)
        k = int(direction.argmax())
        if direction[k] > radius:
            verdict = dual(h, z[k], u[k], t)
            if verdict:
                return dict(verdict, knot=k, iterations=step)
        if np.linalg.norm(p-y, axis=-1).max() < radius:
            verdict = primal(h, x, d, u, t)
            if verdict:
                return dict(verdict, iterations=step)
        reflected = p-z-y
        dist = np.linalg.norm(reflected, axis=-1, keepdims=True)
        target = radius*(1-1.e-6)
        x = z+y+reflected*(target/np.maximum(target, dist))
    return dict(status="unresolved", iterations=LIMIT)


def solve(x, views, c, eps):
    y = demix(views, c)
    exact = integer_views(views, c, eps)
    radius = uncertainty(c, eps)
    return [search(projector(seal(x[0], a), seal(x[1], b)), y, radius, exact)
            for a, b in CHOICES]


def report(previous, fresh):
    old_sha, original = verify(previous)
    new_sha, extra = read_all(fresh)
    check = json.loads((BASE/"interaction.json").read_text())
    if (old_sha, new_sha) != (check["previous"], check["fresh"]):
        raise ValueError("unexpected evidence")
    cases = {name(j):(r["local"], r["views"], .5, j[2]) for j, r in original.items()
             if j[1] == "change"}
    cases.update({name(j):(r["histories"], r["views"], j[1], .16) for j, r in extra.items()})
    panels, summary = {}, {}
    for group, rows in check["panels"].items():
        result = panels[group] = {}
        for key, former in rows.items():
            raw, observations, c, eps = cases.pop(key)
            entries = solve(bits(raw), observations, c, eps)
            fixed, feasible, unresolved = [], [], []
            for i, decision in enumerate(entries):
                a, b = former["entries"][i]["status"], decision["status"]
                if a != b and "unresolved" not in (a, b):
                    raise ArithmeticError("contradiction with earlier search")
                if a == "unresolved" and b != a:
                    fixed.append(i)
                if b == "feasible":
                    feasible.append(i)
                if b == "unresolved":
                    unresolved.append(i)
            result[key] = dict(entries=entries, feasible=feasible, fixed=fixed,
                               unresolved=unresolved, planted=former["planted"])
        series = list(result.values())
        summary[group] = dict(
            feasible_counts=[len(r["feasible"]) for r in series],
            fixed=sum(len(r["fixed"]) for r in series),
            unresolved=sum(len(r["unresolved"]) for r in series),
            planted_feasible=sum(r["planted"] in r["feasible"] for r in series),
            unique_correct=sum(r["feasible"] == [r["planted"]] and not r["unresolved"]
                               for r in series),
            ambiguous=sum(len(r["feasible"]) > 1 for r in series),
            max_steps=max(v["iterations"] for r in series for v in r["entries"]))
    if cases:
        raise ValueError("unaccounted panel")
    return dict(previous=old_sha, fresh=new_sha, summary=summary, panels=panels)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("previous", type=Path)
    cli.add_argument("fresh", type=Path)
    print(json.dumps(report(**vars(cli.parse_args())), separators=(",", ":"), allow_nan=False))
