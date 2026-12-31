"""Fresh panels. Access only a local object's attributes when sealing a packet."""
import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np
import torch

from allocation import Writer, metric, signature
from attribute import frozen, open_indices, outer
from fixture import HELD, QUERY, World, history
from seal import ROOT, digest, evidence, freeze, key
from train import Batch, PRIMARY, model_for, raw_teacher, targets, train

PANELS = list(product(range(34101, 34107), HELD))
SOURCES = ("greedy", "local", "direct", "fixed", "raw", "projected")
ARMS = (*SOURCES, "original", "swapped")
POPULATIONS = ("known", "new")


def frozen_files():
    return dict(freeze(), **{file:sha256((ROOT/file).read_bytes()).hexdigest() for file in
                            ("ALLOCATION.md", "allocation.py", "attribute.py", "new_seal.py")})


@torch.no_grad()
def compile_writers(panel, batch, net, seed):
    fixed = model_for(seed, 3)
    z = dict(raw=raw_teacher(net, batch)[0].numpy(), fixed=raw_teacher(fixed, batch)[0].numpy(),
             direct=panel.y, projected=targets(net, batch, "project_ema").numpy())
    writers = {name:[] for name in SOURCES}
    metrics = {}
    for h, role in ((panel.bodies, "body"), (panel.supports, "support")):
        x = h[:, 0, :4]
        metric_set = {n:metric(x, signature(panel.observed, v, role)) for n, v in z.items()}
        metric_set.update(local=np.eye(4), greedy=np.eye(4))
        np.testing.assert_allclose(metric_set["direct"], metric_set["projected"], atol=1e-9)
        for n in SOURCES:
            w = Writer(x, metric_set[n], greedy=n == "greedy")
            writers[n].append(w)
            metrics[n+"_"+role] = w.g
            metrics[n+"_"+role+"_centers"] = w.centers
    return writers, metrics


def inputs(seed):
    w = World(seed)
    return w.x, w.u


def common_predict(x, u, edges, weights):
    i, j = edges.T
    z = outer(x[i], u[j]) @ weights
    mix = np.column_stack((np.maximum(-QUERY, 0), 1-abs(QUERY), np.maximum(QUERY, 0)))
    return np.einsum("qk,knd->qnd", mix, z)


def lookup(net, role, h):
    # Include the observed-population dictionary in the diagnostic swap.
    p = open_indices(net.seal(role, torch.as_tensor(h)).numpy())
    v = h[:, 0, :4]
    # An unoccupied threshold pattern receives the mean reference vector.
    return np.stack([v[p == j].mean(0) if np.any(p == j) else v.mean(0) for j in range(8)])


@torch.no_grad()
def make(seed, panel, batch, net):
    from target import fit_readout
    kernel = frozen(panel)
    banks, pars = compile_writers(panel, batch, net, seed)
    out = dict(kernel=kernel, **pars)
    projection = fit_readout(batch.y, targets(net, batch, "project_ema"), batch.p)
    body = lookup(net, "body", panel.bodies)
    support = lookup(net, "support", panel.supports)
    out.update(body_lookup=body, support_lookup=support, projection=projection.numpy())
    for pop in POPULATIONS:
        x, u = inputs(seed if pop == "known" else seed+9000)
        for name, (left, right) in banks.items():
            b, s = left.seal(x), right.seal(u)
            y = common_predict(left.open(b), right.open(s), panel.query, kernel)
            prefix = pop+"_"+name
            out[prefix+"_body"], out[prefix+"_support"], out[prefix] = b, s, y
        for suffix in ("", "_body", "_support"):
            if not np.array_equal(out[pop+"_direct"+suffix], out[pop+"_projected"+suffix]):
                raise ArithmeticError("projected and direct allocation disagree")

        b = net.seal("body", torch.as_tensor(history(x)))
        s = net.seal("support", torch.as_tensor(history(u)))
        i, j = batch.query.T
        pred = torch.stack([net.predict(b[i], s[j], torch.full((len(i), 1), q,
                            dtype=torch.double)) for q in QUERY])
        out[pop+"_original"] = (pred @ projection).numpy()
        out[pop+"_swapped"] = common_predict(body[open_indices(b.numpy())],
                          support[open_indices(s.numpy())], panel.query, kernel)
        for name in ("original", "swapped"):
            out[pop+"_"+name+"_body"], out[pop+"_"+name+"_support"] = b.numpy(), s.numpy()
    return out


def run(out):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out.mkdir(exist_ok=False, parents=True)
    files = frozen_files()
    panels = {}
    for job in PANELS:
        panel = evidence(*job)
        batch = Batch(panel)
        model, _ = train(batch, job[0], 3, PRIMARY)
        payload = make(job[0], panel, batch, model)
        np.savez(out/(key(job)+".npz"), **payload)
        panels[key(job)] = dict(panel=digest(vars(panel)), payload=digest(payload))
    assert files == frozen_files()
    (out/"new_seal.json").write_text(json.dumps(dict(files=files, panels=panels),
                                     sort_keys=True, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    run(cli.parse_args().out)
