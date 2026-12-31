"""Exhaust the 15 x 15 choices of competing signs on the original complete grids."""
import csv
from itertools import combinations, product
import json
import sys

import numpy as np

from packets import ACTIONS, CONSTANTS, HERE, ONE, PARITY, SIGNS, energy, load, losses, mates, restricted
from evaluate import calibration, global_policies, grid
from writers import average, center_supports, certify, independent, optimize

OPTIONS = list(combinations(range(6), 2))
NAMES = ("fixed", "with_parity", "one", "independent", "joint_scalar")


def permutation(suffix):
    """For each canonical index return the source index in the original grid."""
    order = [i for i in range(6) if i not in suffix] + list(suffix)
    return ((SIGNS > 0) @ (1 << (5-np.array(order)))).astype(int)


def error(f, pair):
    residual = center_supports(f - average(f, *pair))
    return float(np.sqrt(2*np.mean(residual**2)))


def scan():
    tables, _ = grid(load())
    rows = []
    for (r, k), outputs in tables.items():
        train = calibration(tables, (r, k))["scalar"]
        test = outputs["scalar"]
        global_choice, _ = global_policies(train)
        baseline = error(test, global_choice[0])
        for a, b in product(OPTIONS, repeat=2):
            ix = np.ix_(permutation(a), permutation(b))
            e = energy(train[ix])
            both, left, right = losses(e)
            independent_pair = independent(left[:, :2], right[:, :2])
            # A strict constant-sign best response to every opposite policy
            # certifies optimality. Use the exact joint solver otherwise.
            binary = both[:, :, :2, :2]
            strict = certify(binary, independent_pair)["strict"] == [16, 16]
            joint = independent_pair if strict else optimize(binary)[0]
            rules = [restricted(both, CONSTANTS), restricted(both, [0, 65535, PARITY]),
                     restricted(both, ONE), independent_pair, joint]
            label = lambda t: "".join(str(i+1) for i in t)
            row = dict(radius=r, speed=float(ACTIONS[k]), body=label(a), support=label(b),
                       global_rms=baseline, strict=int(strict))
            for name, pair in zip(NAMES, rules, strict=True):
                row[name] = error(test[ix], tuple(map(mates, pair)))
                row[name+"_B"], row[name+"_S"] = map(int, pair)
            rows.append(row)
    return rows


def summary(rows):
    if len(rows) != 9*225:
        raise ValueError("incomplete sweep")
    labels = [(r["body"], r["support"]) for r in rows[:225]]
    if any((row["body"], row["support"]) != labels[i % 225] for i, row in enumerate(rows)):
        raise ValueError("unexpected row order")
    scores = {name: np.sqrt(np.mean(np.array([float(r[name]) for r in rows]).reshape(9, 225)**2, axis=0))
              for name in NAMES + ("global_rms",)}
    result = dict(cells=len(rows), strict=sum(int(r["strict"]) for r in rows),
                  different=sum(any(r["joint_scalar_"+s] != r["independent_"+s] for s in ("B", "S"))
                                for r in rows))
    for name in NAMES + ("global_rms",):
        score = scores[name]
        data = dict(median=float(np.median(score)), worst=float(score.max()), pilot=float(score[-1]))
        for base in ("fixed", "with_parity", "global_rms"):
            change = 1 - score/scores[base]
            data["vs_"+base] = dict(median=float(np.median(change)), worst=float(change.min()),
                                     pilot=float(change[-1]), better=int((change > 1e-10).sum()),
                                     worse=int((change < -1e-10).sum()), five=int((change >= .05).sum()))
        result[name] = data
    return result


if __name__ == "__main__":
    data = scan()
    writer = csv.DictWriter(sys.stdout, fieldnames=data[0].keys(), lineterminator="\n")
    writer.writeheader()
    for row in data:
        writer.writerow({k: format(v, ".12g") if isinstance(v, float) else v for k, v in row.items()})
    print(json.dumps(summary(data), indent=2), file=sys.stderr)
