"""Independent verification via scalar linear programming (optional SciPy)."""
from itertools import product
import json

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, hstack, vstack

from audit import ACTIONS, HERE, frozen_grid


def linear_program(table, body_codes, support_codes):
    """Minimize twice the uniform residual after one free offset per body and q.

    This formulation uses no graph construction, cycle search or pairwise labels.
    """
    t, n, m = table.shape
    _, b = np.unique(body_codes, axis=0, return_inverse=True)
    _, s = np.unique(support_codes, axis=0, return_inverse=True)
    nb, ns = int(b.max()+1), int(s.max()+1)
    q, i, j = np.indices((t, n, m)).reshape(3, -1)
    idx = np.arange(table.size)
    col = ((q*nb+b[i])*ns + s[j])
    offset = t*nb*ns + q*n + i
    design = coo_matrix((np.ones(2*len(idx)), (np.tile(idx, 2), np.r_[col, offset])),
                        shape=(len(idx), t*(nb*ns+n)))
    inequalities = hstack((vstack((design, -design)), -np.ones((2*len(idx), 1))))
    cost = np.zeros(inequalities.shape[1])
    cost[-1] = 2.
    result = linprog(cost, A_ub=inequalities, b_ub=np.r_[table.ravel(), -table.ravel()],
                     bounds=(None, None), method="highs")
    if not result.success:
        raise ArithmeticError(result.message)
    return float(result.fun)


if __name__ == "__main__":
    with np.load(HERE.parent / "shared.npz", allow_pickle=False) as archive:
        params = dict(archive)
    signs = np.array(list(product((-1., 1.), repeat=6)))
    errors = []
    for row in json.loads((HERE / "writer.json").read_text()):
        table = np.stack([frozen_grid(params, signs, row["radius"], i)[1][..., 0]
                          for i in range(len(ACTIONS))])
        for i, j in product(range(6), repeat=2):
            lp = linear_program(table, np.delete(signs, i, axis=1), np.delete(signs, j, axis=1))
            errors.append(abs(lp-row["errors"][i][j]))
        print(row["radius"], len(errors), max(errors), flush=True)
    if max(errors) > 1e-4:
        raise AssertionError("program and cycle bound disagree")
