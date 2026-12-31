"""Unseal the entire target rectangle after checking all proposals."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from bridge import DOUBLE, SINGLE, T
from cross_seal import ARMS, forecast, identity, metadata, record, sources
from geometry import COMMANDS, KNOTS, TOL, lerp
from sources import Frozen, HERE
from writers import expand


def audit(w, panels):
    family = identity(w).rsplit("_", 1)[0]
    scale = panels[0].scale
    offset = panels[0].offset
    knots = (w.read(T, KNOTS)-offset)/scale
    middle = (w.read(T, COMMANDS)-offset)/scale
    direction = w.direction*scale
    out = {}
    for p in panels:
        methods = {}
        for method, values in p.predictions().items():
            full = values if method == "center" else expand(values, p.methods[method])
            z = full.reshape(3, 64, -1)[:, T]
            data = {}
            for key, actual, y in (("knots", knots, z), ("middle", middle, lerp(z, COMMANDS))):
                err = y-actual
                d, a = DOUBLE @ err, SINGLE @ err
                data[key] = dict(worst=float(np.linalg.norm(d, axis=-1).max()),
                                 interaction=float(np.mean(np.sum(d*d, -1))),
                                 support=float(np.mean(np.sum(a*a, -1))),
                                 task_interaction=float(np.mean((d @ direction)**2)),
                                 task_support=float(np.mean((a @ direction)**2)),
                                 cell=float(np.max(np.linalg.norm(err, axis=-1))))
                if (not isinstance(w, Frozen) and p.name in ("chosen", "complete")
                        and method == "center" and max(data[key].values()) > TOL):
                    raise ArithmeticError("failed in-family reconstruction")
            methods[method] = data
        out[p.name] = methods
    return dict(name=identity(w), family=family, scores=out)


def pool(records):
    out = {}
    for design in ARMS:
        out[design] = {}
        for name in ("center", "fixed", "independent", "squared"):
            result = {}
            for k in ("knots", "middle"):
                rows = [r["scores"][design][name][k] for r in records]
                vals = np.array([s["worst"] for s in rows])
                a = dict(mean_max=float(vals.mean()), max=float(vals.max()),
                         max_cell=float(max(s["cell"] for s in rows)))
                for m in ("interaction","support","task_interaction","task_support"):
                    a[m+"_rmse"] = float(np.sqrt(np.mean([s[m] for s in rows])))
                other = [r["scores"]["deficient"][name][k]["worst"] for r in records]
                a["wins_vs_deficient"] = int(np.sum(np.array(other)-vals > 1e-9))
                result[k] = a
            out[design][name] = result
    return dict(n=len(records), outcomes=out)


def evaluate(cache=None):
    raw = (HERE/"crossing_seal.json").read_bytes()
    sealed = json.loads(raw)
    if sealed["metadata"] != metadata():
        raise ValueError("protocol or design changed")
    batch = []
    for i, w in enumerate(sources(cache)):
        panels = [forecast(w, arm) for arm in ARMS]
        expected = sealed["records"][i]
        if isinstance(w, Frozen) and w.name == "pilot_1801":
            # This one pilot was corrected after exposure. Preserve the old
            # digest, verify the historical replay and label the new value.
            from pilot_replay import reproduce
            repair = json.loads((HERE/"correction.json").read_bytes())
            if json.loads(json.dumps(reproduce(w))) != repair:
                raise ValueError("pilot correction mismatch")
            expected = repair["corrected"]
        if json.loads(json.dumps(record(w, panels), allow_nan=False)) != expected:
            raise ValueError("seal mismatch at "+identity(w))
        batch.append((w, panels))
    if len(batch) != (25 if cache is None else 43):
        raise ValueError("incomplete verification")
    results = [audit(w, p) for w, p in batch]
    return dict(seal=sha256(raw).hexdigest(), corrected_pilot="correction.json",
                synthetic=pool(results[:24]),
                by_family={k:pool([r for r in results if r["family"] == k])
                           for k in sorted({r["family"] for r in results})}, records=results)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path)
    print(json.dumps(evaluate(cli.parse_args().cache), separators=(",", ":"), allow_nan=False))
