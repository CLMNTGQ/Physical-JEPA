"""Exact or width-constrained deployment for targets depending on sign products."""
import json

import numpy as np
import torch

from capsule import target, ProductOpening
from target_audit import (FAMILIES, TEACHERS, SWEEP, SIGNS, archives, Forecast, frame,
                          relative)


def inspect(teacher, b, family):
    mixed, _ = frame(family)
    # Directions are known inputs of this synthetic law. Regenerate them
    # directly, never by fitting to any response from the evaluation grid.
    p = np.linalg.qr(np.random.default_rng(38000+family).normal(size=(160, 5)))[0].T
    opening = ProductOpening.compile(teacher, b, torch.from_numpy(p[:3]))
    codes = torch.tensor((((SIGNS+1)//2) @ [1, 2, 4]).astype(np.uint8)).view(-1, 1)
    left, right = codes.repeat_interleave(16, 0), codes.repeat(16, 1)
    curve = opening.residual_curve().numpy()
    truth = target(teacher, b+mixed, b, "pre").numpy()
    errors = []
    for k in range(1, 8):
        module = ProductOpening(opening.coefficients[:k], opening.modes[:k])
        prediction = module(left, right).numpy().reshape(truth.shape)
        errors.append(relative(prediction, truth))
    np.testing.assert_allclose(errors, curve, atol=1e-10, rtol=0.)
    # An arbitrary width-k bilinear opening has unfolding rank at most k.
    sv = np.linalg.svd(truth.reshape(16, -1), compute_uv=False)
    lower = [np.linalg.norm(sv[k:])/np.linalg.norm(sv) for k in range(1, 8)]
    np.testing.assert_allclose(lower, curve, atol=1e-10, rtol=0.)
    return dict(order=opening.modes.tolist(), curve=curve.tolist(),
                max_gap=float(np.max(np.abs(np.array(errors)-lower))),
                reconstruction=errors[-1])


def run():
    torch.set_num_threads(1)
    saved = dict(archives())
    rows = {}
    for seed in TEACHERS:
        model = Forecast(SWEEP/"weights"/f"paired-{seed}.npz")
        teacher = model.net.teacher.double().eval()
        for family in FAMILIES:
            b = torch.from_numpy(((saved[family].astype(float)-model.mean)/model.std).ravel())
            rows[f"{seed}_{family}"] = inspect(teacher, b, family)
    curves = np.array([r["curve"] for r in rows.values()])
    return dict(first_three=sum(set(r["order"][:3]) == {0, 1, 2} for r in rows.values()),
                min=curves.min(0).tolist(), median=np.median(curves, axis=0).tolist(),
                max=curves.max(0).tolist(), max_gap=max(r["max_gap"] for r in rows.values()),
                reconstruction=max(r["reconstruction"] for r in rows.values()), records=rows)


if __name__ == "__main__":
    print(json.dumps(run(), separators=(",", ":"), allow_nan=False))
