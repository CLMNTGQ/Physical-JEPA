"""Frozen teacher expressivity on synthetic interactions around archived anchors."""
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
import torch

from capsule import target
from writer import FEATURES, TOL

BASE = Path(__file__).resolve().parent
SWEEP = BASE.parents[2]/"sweep"
sys.path.insert(0, str(SWEEP))
from infer import Forecast

MODES = ("post", "pre", "tangent")
TEACHERS = tuple(range(62181, 62186))
FAMILIES = tuple(range(320, 352))
SIGNS = 2*FEATURES[:, [8, 4, 3]]-1
NUISANCE = 2*FEATURES[:, 1]-1
PAIR = SIGNS[:, [0, 0, 1]]*SIGNS[:, [1, 2, 2]]
WIDE = np.column_stack((SIGNS, PAIR, SIGNS.prod(1)))


def profile_stats(y):
    """Count equal centered row or column signatures and their numerical rank."""
    x = y.reshape(len(y), -1)
    tol = TOL*max(1., np.linalg.norm(x))
    same = np.linalg.norm(x[:, None]-x[None, :], axis=2) <= tol
    if np.any((same.astype(int) @ same.astype(int) > 0) & ~same):
        raise ArithmeticError("unstable class cut")
    s = np.linalg.svd(x, compute_uv=False)
    return int(len(np.unique(same, axis=0))), int(np.sum(s > TOL*max(1., s[0])))


def relative(y, reference):
    return float(np.linalg.norm(y-reference)/max(1.e-15, np.linalg.norm(reference)))


def projection_error(y, basis):
    p = (basis@basis.T)/len(basis)
    pred = np.einsum("ia,abk,bj->ijk", p, y, p, optimize=True)
    return relative(pred, y)


def stats(y):
    (a, r), (b, s) = profile_stats(y), profile_stats(y.swapaxes(0, 1))
    return dict(classes=[a, b], width=[r, s], three=projection_error(y, SIGNS),
                seven=projection_error(y, WIDE))


def scalar_check():
    """Exact dyadic arithmetic at alpha=1/16. Every rectangle fits in int64."""
    r = SIGNS@SIGNS.T
    z = r+NUISANCE[:, None]+NUISANCE[None, :]
    g = lambda v:16*v+v*v
    out = {}
    for key, y in (("post", g(z)), ("pre", g(r)), ("tangent", 16*r)):
        c = y-y.mean(0)-y.mean(1)[:, None]+y.mean()
        out[key] = stats(c[:, :, None]/16)
    # Any non-twin collision costs at least this much on some rectangle.
    gap = np.ptp(g(z)[:, None]-g(z)[None], axis=-1)
    other = np.any(SIGNS[:, None] != SIGNS[None], axis=-1)
    # When all classes are correct, the same packet rectangle must serve all
    # sixteen choices of the two left and two right nuisance signs.
    groups = np.argsort((SIGNS+1) @ np.array([4, 2, 1])).reshape(8, 2)
    a = np.array(list(product(range(8), repeat=4)))
    n = np.array(list(product(range(2), repeat=4)))
    i, j, k, l = [groups[a[:, t, None], n[None, :, t]] for t in range(4)]
    def changes(v):
        return v[i, k]-v[i, l]-v[j, k]+v[j, l]
    spread = int(np.ptp(changes(g(z)), axis=1).max())
    upper = int(abs(changes(g(z)-g(r))).max())
    out["worst"] = dict(other_collision_min=float(gap[other].min()/16),
                        common_partition_lower=spread/32, construction_upper=upper/16)
    return out


def archives():
    for start in FAMILIES[::8]:
        with np.load(SWEEP/"bank"/f"inputs-{start}.npz", allow_pickle=False) as data:
            # Load and tile vary on historical edges 0 and 2. The reference
            # in the middle must be literally identical in every candidate.
            histories = data["history"][:, :, :, 0, 1, 0]
            if not np.all(histories == histories[:, :1, :1]):
                raise ValueError("middle edge is not shared")
            for family, h in zip(data["family"], histories[:, 0, 0], strict=True):
                yield int(family), h


def frame(family):
    p = np.linalg.qr(np.random.default_rng(38000+family).normal(size=(160, 5)))[0].T
    mixed = (SIGNS[:, None]*SIGNS[None]) @ p[:3]
    additive = NUISANCE[:, None, None]*p[3]+NUISANCE[None, :, None]*p[4]
    return torch.from_numpy(mixed), torch.from_numpy(additive)


def measure(teacher, b, family):
    mixed, additive = frame(family)
    result = {}
    for mode in MODES:
        f = lambda y:target(teacher, y, b, mode).numpy()
        clean = f(b+mixed)
        if mode == "pre":
            nonlinear = clean
        y = f(b+mixed+additive)
        row = dict(stats(y), drift=relative(y, clean),
                   placebo=float(np.linalg.norm(f(b+additive))))
        if mode == "tangent":
            # Basis of coordinate products is orthogonal on this full grid.
            image = np.einsum("ik,jk,ijd->kd", SIGNS, SIGNS, y)/256
            singular = np.linalg.svd(image, compute_uv=False)
            row.update(minimum=float(singular[-1]), condition=float(singular[0]/singular[-1]),
                       change=relative(clean, nonlinear))
        result[mode] = row
    return result


def summarize(rows, mode):
    x = [r[mode] for r in rows]
    metrics = ["three", "seven", "drift", "placebo"]
    if mode == "tangent":
        metrics += ["minimum", "condition", "change"]
    values = {}
    for k in metrics:
        a = np.array([v[k] for v in x])
        values[k] = [float(a.min()), float(np.median(a)), float(a.max())]
    for k in ("classes", "width"):
        counts = {}
        for v in x:
            label = "/".join(map(str, v[k]))
            counts[label] = counts.get(label, 0)+1
        values[k] = counts
    feature = "three" if mode == "tangent" else "seven"
    values["passes"] = sum(r["classes"] == [8, 8] and r[feature] <= TOL
                            and r["placebo"] <= TOL and r["drift"] <= TOL for r in x)
    return values


def run():
    torch.set_num_threads(1)
    saved = dict(archives())
    if tuple(saved) != FAMILIES:
        raise ValueError("missing anchors")
    rows = {}
    source = [SWEEP/"bank"/f"inputs-{k}.npz" for k in FAMILIES[::8]]
    for seed in TEACHERS:
        file = SWEEP/"weights"/f"paired-{seed}.npz"
        source.append(file)
        model = Forecast(file)
        teacher = model.net.teacher.double().eval()
        for family, h in saved.items():
            b = torch.from_numpy(((h.astype(float)-model.mean)/model.std).ravel())
            rows[f"{seed}_{family}"] = measure(teacher, b, family)
    return dict(scalar=scalar_check(), order=["min", "median", "max"],
                summary={m:summarize(rows.values(), m) for m in MODES},
                archives={str(p.relative_to(SWEEP)):sha256(p.read_bytes()).hexdigest()
                          for p in source}, records=rows)


if __name__ == "__main__":
    print(json.dumps(run(), separators=(",", ":"), allow_nan=False))
