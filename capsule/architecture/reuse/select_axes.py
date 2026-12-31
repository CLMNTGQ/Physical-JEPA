"""Exploratory selection across axis choices, separate from the held-pair test."""
import argparse
import json
from pathlib import Path

import numpy as np

from packets import ACTIONS, HERE, RADII, load, values
from evaluate import calibration, grid
from writers import average, center_supports
from routing import costs, energies, joint_costs, mate, optimum, rules


def select(f):
    x = center_supports(f)
    joint = joint_costs(x)
    picks = {}
    for key, tensor in (("body", x), ("support", x.swapaxes(0, 1))):
        e, g = energies(tensor)
        minimum, rule = optimum(e, g)
        np.testing.assert_allclose(minimum, costs(e, g).min(), rtol=1e-10, atol=1e-13)
        picks[key] = dict(rule=list(rule), fixed=int(e.argmin()),
                          minimum=float(minimum), best_constant=float(e.min()))

    def best(s):
        i, j = np.unravel_index(s.argmin(), s.shape)
        return [list(rules(6)[int(k)]) for k in (i, j)]

    policies = dict(fixed=best(joint[:6, :6]),
                    independent=[picks[k]["rule"] for k in ("body", "support")],
                    joint=best(joint))
    for pair in policies.values():
        u, v = (mate(6, rule) for rule in pair)
        actual = np.mean((x-average(x, u, v))**2)
        i, j = (rules(6).index(tuple(rule)) for rule in pair)
        np.testing.assert_allclose(joint[i, j], actual, atol=1e-12)
    return policies, picks


def compare(tables):
    rows = []
    for (r, k), truth in tables.items():
        train = calibration(tables, (r, k))["scalar"]
        policies, details = select(train)
        f = truth["scalar"]
        metrics = {}
        for name, pair in policies.items():
            t = center_supports(f-average(f, *(mate(6, rule) for rule in pair)))
            metrics[name] = dict(signed=float(np.sqrt(2*np.mean(t**2))),
                                 double_change=float(2*np.sqrt(np.mean((t-t.mean(0))**2))))
        rows.append(dict(radius=r, speed=float(ACTIONS[k]), policies=policies,
                         calibration=details, scores=metrics))
    summary = {}
    for key in ("fixed", "independent", "joint"):
        item = {}
        for metric in ("signed", "double_change"):
            s = np.array([row["scores"][key][metric] for row in rows])
            ref = np.array([row["scores"]["fixed"][metric] for row in rows])
            item[metric] = dict(pooled=float(np.linalg.norm(s)/3),
                                relative_reduction=float(1-np.linalg.norm(s)/np.linalg.norm(ref)),
                                wins=int((s < ref-1e-10).sum()), losses=int((s > ref+1e-10).sum()))
        summary[key] = item
    return dict(summary=summary, rows=rows)


def run(archive):
    from crossfit import read_fit
    models = json.loads((archive/"registry.json").read_text())["fits"]
    results = dict(pilot=compare(grid(load())[0]))
    for fit in models:
        if fit["name"] != "interventions":
            continue
        p, inputs, _ = read_fit(archive, fit)
        tables = {(r, k): values(p, *inputs[r], k) for r in RADII for k in range(3)}
        results[str(fit["seed"])] = compare(tables)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.archive), indent=2, allow_nan=False))
