"""Analytic check of the effect of a new mass. Evaluation only."""
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from panels_capsule import ACTIONS, BLOCK, DONOR, N, save
from experiment import design
from score_capsule import targets


def spring(m, k, v, t=.2):
    """Underdamped spring, damping 3 N s/m. Return displacement in mm."""
    alpha = 1.5/m
    w = np.sqrt(k/m-alpha**2)
    return 1000.*v*np.exp(-alpha*t)*np.sin(w*t)/w


def changes(mass, stiffness):
    x = spring(mass[:, None, None], stiffness[..., None], ACTIONS)
    return x[:, 0]-x[:, 1]


def run(folder, dest):
    mass, stiffness, _, _ = design()
    ids = np.arange(0, N, 3)
    calls = np.r_[ids, DONOR[ids]]
    m = mass[calls]
    k = np.tile(stiffness[ids], (2, 1))
    original = changes(m, k)
    target = targets(("mixed", 0), .002)[np.r_[ids, N+ids], :, 9]
    drift = np.max(np.abs(original-target))
    if drift >= .01:
        raise ValueError("Check integration")
    cases = {}
    for body, body_values in [("low", m-.6), ("high", m)]:
        for spring_name, spring_values in [("low", 100.+(k-220.)*2./3.), ("high", k)]:
            first, second = np.split(changes(body_values, spring_values), 2)
            cases[body+"_"+spring_name] = (second-first)[None]
    truth = cases["high_high"]
    forecast = np.stack([np.load(folder/f"mixed_interventions_{s}_full_0.npy", allow_pickle=False)
                         for s in range(1801, 1807)])
    cases["jepa"] = forecast[..., 9][:, N+ids]-forecast[..., 9][:, ids]
    rows = []
    for case, values in cases.items():
        for label, ix in [("1", ids < BLOCK), ("2", ids >= BLOCK), ("both", ids >= 0)]:
            for j, speed in enumerate(ACTIONS):
                x, y = values[:, ix, j], truth[:, ix, j]
                agree, tie = int(np.sum(x*y > 0)), int(np.sum(x*y == 0))
                rows.append(dict(range_or_model=case, block=label, speed=speed, families=ix.sum(),
                                 fits=len(x), agree=agree, ties=tie, agreement=(agree+.5*tie)/x.size,
                                 projection=np.mean(x*y)/np.mean(y*y), rms_mm=np.sqrt(np.mean(x*x)),
                                 max_analytic_gap_mm=drift))
    save(dest/"signs.csv", rows)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
