"""Score known and unseen objects only after checking all frozen forecasts."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from fixture import HELD, QUERY, World
from new_seal import ARMS, PANELS, POPULATIONS, ROOT, digest, evidence, frozen_files, inputs, key
from score import TOL, aggregate, measures


def verify(cache):
    raw = (ROOT/"new_seal.json").read_bytes()
    sealed = json.loads(raw)
    if (cache/"new_seal.json").read_bytes() != raw or sealed["files"] != frozen_files():
        raise ValueError("unexpected archive")
    rows = {}
    for job in PANELS:
        p = evidence(*job)
        with np.load(cache/(key(job)+".npz"), allow_pickle=False) as f:
            data = dict(f)
        if sealed["panels"][key(job)] != dict(panel=digest(vars(p)), payload=digest(data)):
            raise ValueError("allocation mismatch")
        rows[job] = p, data
    return sha256(raw).hexdigest(), rows


def decision(table, name, reference):
    a, b = table[name], table[reference]
    checks = dict(primary=a["worst"] < b["worst"]-TOL, signed=a["signed"] <= b["signed"]+TOL,
                  contexts=bool(np.all(np.array(a["blocks"]) <= np.array(b["blocks"])+TOL)))
    return dict(reference=reference, passed=all(checks.values()), **checks)


def summarize(scores, pop, layout):
    keys = [key(job) for job in PANELS if job[1] == layout]
    table = {name:aggregate([scores[j][pop][name] for j in keys]) for name in ARMS}
    best = min(("direct", "fixed", "local", "greedy"), key=lambda n:table[n]["worst"])
    return dict(table=table, raw=decision(table, "raw", best),
                projected=decision(table, "projected", "direct"),
                direct=decision(table, "direct", "local"),
                raw_wins=sum(max(scores[j][pop]["raw"]["block"])+TOL <
                             max(scores[j][pop][best]["block"]) for j in keys))


def report(cache):
    sha, rows = verify(cache)
    scores = {}
    for job in PANELS:
        panel, values = rows[job]
        record = {}
        for pop in POPULATIONS:
            w = World(job[0])
            if pop == "new":
                w.x, w.u = inputs(job[0]+9000)
                for x, h in ((w.x, panel.bodies), (w.u, panel.supports)):
                    if set(map(tuple, x)) & set(map(tuple, h[:, 0, :4])):
                        raise ValueError("unexpected overlap")
            y = (w.observe(panel.query, QUERY)-panel.mean)/panel.scale
            record[pop] = {n:measures(values[pop+"_"+n], y) for n in ARMS}
        scores[key(job)] = record
    summary = {pop:{layout:summarize(scores, pop, layout) for layout in HELD}
               for pop in POPULATIONS}
    return dict(seal=sha, summary=summary, records=scores)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path)
    print(json.dumps(report(cli.parse_args().cache), indent=2, allow_nan=False))
