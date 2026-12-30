"""Finite witness sets for the uniform-error requirement. Evaluator only."""
import numpy as np

from panels_capsule import ACTIONS, N, save
from experiment import design
from dynamics import simulate

TOLERANCES = (.1, .5, 1.)
GUARD = .01


def separated(values, epsilon):
    """Maximin greedy packing in the three-command infinity norm."""
    nearest = np.full(len(values), np.inf)
    selected = []
    while np.max(nearest) > 2*(epsilon+GUARD):
        j = int(np.argmax(nearest))
        selected.append(j)
        nearest = np.minimum(nearest, np.abs(values-values[j]).max(axis=1))
    return np.array(selected)


def min_gap(y):
    d = np.abs(y[:, None]-y[None]).max(axis=-1)
    return d[np.triu_indices(len(y), 1)].min() if len(y) > 1 else np.inf


def run(output):
    _, k, tau, _ = design()
    summary, certificate = [], []
    for law in range(4):
        ids = np.arange(N) if law == 3 else np.arange(law, N, 3)
        labels = [(int(i), side) for i in ids for side in ("A", "B")]

        def table(dt):
            return simulate(1.30, k[ids].reshape(-1, 1), tau[ids].reshape(-1, 1),
                            ACTIONS, law, dt=dt)[..., 9]

        coarse, fine = table(.002), table(.001)
        drift = np.max(abs(coarse-fine))
        if drift >= GUARD:
            raise ValueError("Unresolved common-partner trajectories")
        for tol in TOLERANCES:
            choose = separated(coarse, tol)
            gap = min_gap(fine[choose])
            if gap <= 2*tol:
                raise ValueError("Invalid separation certificate")
            count = len(choose)
            base = dict(law=law, epsilon_mm=tol)
            summary.append(dict(**base, supports=len(coarse), packed=count,
                                necessary_bits=(count-1).bit_length(),
                                smallest_gap_mm=gap, max_drift_mm=drift))
            for j in choose:
                family, side = labels[j]
                certificate.append(dict(**base, family=family, side=side,
                                        **dict(zip(("slow_mm", "middle_mm", "fast_mm"),
                                                   fine[j], strict=True))))
    save(output/"bound.csv", summary)
    save(output/"witnesses.csv", certificate)
