"""Retrospective fixed-target error bounds. Compare to the SAME nonlinear target."""
import json

import numpy as np
import torch

from capsule import target
from target_audit import (FAMILIES, TEACHERS, SWEEP, SIGNS, WIDE, archives, Forecast, frame,
                          projection_error, relative)


def tail(y):
    s = np.linalg.svd(y.reshape(len(y), -1), compute_uv=False)
    return float(np.linalg.norm(s[3:])/np.linalg.norm(s))


def compare(teacher, anchor, family):
    mixed, _ = frame(family)
    raw = anchor+mixed
    reference = target(teacher, raw, anchor, "pre").numpy()
    tangent = target(teacher, raw, anchor, "tangent").numpy()
    p = SIGNS@SIGNS.T/16
    optimum = np.einsum("ia,abk,bj->ijk", p, reference, p, optimize=True)
    lo = max(tail(reference), tail(reference.swapaxes(0, 1)))
    best = relative(optimum, reference)
    actual = relative(tangent, reference)
    wide = projection_error(reference, WIDE)
    extra = np.linalg.norm(tangent-optimum)/np.linalg.norm(reference)
    if lo > best+1e-10 or best > actual+1e-10 or abs(actual**2-best**2-extra**2) > 1e-10:
        raise ArithmeticError("projection consistency")
    return dict(width3_lower=lo, fixed_signs_optimum=best, tangent=actual,
                seven=wide, excess=actual-best, projection_fraction=(best/actual)**2)


def run():
    torch.set_num_threads(1)
    saved = dict(archives())
    rows = {}
    for seed in TEACHERS:
        model = Forecast(SWEEP/"weights"/f"paired-{seed}.npz")
        teacher = model.net.teacher.double().eval()
        for family in FAMILIES:
            b = torch.from_numpy(((saved[family].astype(float)-model.mean)/model.std).ravel())
            rows[f"{seed}_{family}"] = compare(teacher, b, family)
    out = {}
    for k in next(iter(rows.values())):
        a = np.array([v[k] for v in rows.values()])
        out[k] = [float(a.min()), float(np.median(a)), float(a.max())]
    return dict(order=["min", "median", "max"], summary=out, records=rows)


if __name__ == "__main__":
    print(json.dumps(run(), separators=(",", ":"), allow_nan=False))
