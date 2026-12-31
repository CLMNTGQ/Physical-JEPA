"""Post hoc decomposition of the pilot capacity gap. No fitted or held score."""
import json
import numpy as np

from capacity import B, S, SIGNS, center_supports, dictionary, grid, load, packet_signs, terms
from basis import monomials
from packets import ACTIONS


def coordinates(rule):
    x = packet_signs(SIGNS, rule)
    keys = [()]+monomials(5, 5)
    features = np.column_stack([x[:, term].prod(1) for term in keys])
    np.testing.assert_array_equal(features.T @ features, 64*np.eye(32))
    degree = np.array([len(t) for t in keys])
    retained = np.array([t == () or t in dictionary(6, rule) for t in keys])
    return features, degree, retained


def breakdown(values):
    e = np.array(values)
    total = e.sum()
    return dict(by_degree=e.tolist(), extra_signed_rmse=float(np.sqrt(2*total)),
                support_only=float(np.sqrt(2*e[0].sum())),
                mixed=float(np.sqrt(2*e[1:].sum())),
                extra_double_rmse=float(2*np.sqrt(e[1:].sum())),
                mixed_fraction=float(e[1:].sum()/total),
                through_degree_three=float(e[:4, :4].sum()/total))


def run():
    x, dx, u = coordinates(B)
    y, dy, v = coordinates(S)
    rows = []
    for (r, k), outputs in grid(load())[0].items():
        t = center_supports(outputs["scalar"][:, :, 0])
        coef = (x.T @ t @ y)/64**2
        # The packet optimum is the full 32 by 32 sign-product expansion.
        extra = np.where(u[:, None] & v[None, :], 0., coef)
        e = np.zeros((6, 6))
        np.add.at(e, (dx[:, None], dy[None, :]), extra**2)
        rows.append(dict(radius=r, speed=float(ACTIONS[k]), **breakdown(e)))
    avg = np.mean([r["by_degree"] for r in rows], axis=0)
    return dict(pooled=breakdown(avg), rows=rows)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
