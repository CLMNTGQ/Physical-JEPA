"""Reference observability under an unknown positive gain, without dynamics."""
import json

import numpy as np
from scipy.optimize import linprog


def collision(h, k, gain_bounds, anchor=()):
    """Minimum infinity distance between two possible noiseless histories.

    Each recording has its own constant gain. If observed, the same standard
    anchor shares that recording's gain. Every coordinate can have bounded
    additive error. The two worlds can agree exactly at half the distance.
    """
    u, v = np.asarray(h, float).ravel(), np.asarray(k, float).ravel()
    if not len(u) or u.shape != v.shape or not 0 < gain_bounds[0] <= gain_bounds[1]:
        raise ValueError("two compatible records and positive gains required")
    x, y = (np.r_[w, np.asarray(anchor, float).ravel()] for w in (u, v))
    design = np.column_stack([x, -y])
    a = np.column_stack([np.vstack((design, -design)), -np.ones(2*len(x))])
    solution = linprog([0., 0., 1.], A_ub=a, b_ub=np.zeros(len(a)),
                       bounds=[gain_bounds, gain_bounds, (0., None)], method="highs")
    if not solution.success:
        raise ArithmeticError(solution.message)
    g, p, d = solution.x
    return dict(gains=[float(g), float(p)], distance=float(d),
                minimum_noise=float(d/2), common_record=((g*x+p*y)/2).tolist())


if __name__ == "__main__":
    print(json.dumps({key: collision([1, 2], [2, 4], (1, 2), anchor)
                      for key, anchor in (("unknown_gain", ()), ("one_anchor", (1,)))},
                     indent=2))
