"""Independent check of Proposition 30. Does not select a P1 hyperparameter."""
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"reliability"))
from robust import cut_distances, recover_two, safe
from protect import affine_cuts, labels, population, rotation


def screen(x, eps):
    """If there are two unit-gradient cuts under the input model, can they be isolated?"""
    _, values = cut_distances(x)
    a, b = np.sort(values)[1:3]
    flag = "incompatible" if a > eps else ("isolated" if b > eps else "ambiguous")
    return dict(second=float(a), third=float(b), status=flag)


def run():
    rows = []
    eps = .04
    for seed in range(36001, 36007):
        rng = np.random.default_rng(seed+100)
        q = rotation(seed, 4)
        for role in (0, 1):
            x = population(seed)[role] @ q
            z = population(seed+9000)[role] @ q
            radius = safe(x, z)["radius"]
            a, b = rng.normal(size=(2, *x.shape))
            noisy = x+eps*a/np.linalg.norm(a, 2)
            fresh = z+eps*b/np.linalg.norm(b, axis=1, keepdims=True)
            out = screen(noisy, eps)
            reference = labels(np.concatenate((x, z)), affine_cuts(x))
            predicted = labels(np.concatenate((noisy, fresh)), recover_two(noisy))
            matches = set(map(tuple, reference.T)) == set(map(tuple, predicted.T))
            if eps < radius and not matches:
                raise ArithmeticError("contradicts the sufficient radius")
            unstructured = rng.uniform(-1, 1, size=x.shape)
            rows.append(dict(seed=seed, role=role, radius=radius, within=eps < radius,
                             planted=out, labels_match=matches,
                             continuous=screen(unstructured, eps)))
    return dict(error_bound=eps, covered=sum(r["within"] for r in rows),
                isolated=sum(r["planted"]["status"] == "isolated" for r in rows),
                recovered=sum(r["labels_match"] for r in rows),
                rejected=sum(r["continuous"]["status"] == "incompatible" for r in rows),
                rows=rows)


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False, indent=2))
