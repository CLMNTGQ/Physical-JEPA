"""Verify old weights, reconstruct training-only calibration once, seal before scoring."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from packets import HERE, RADII, SIGNS, load, select
from codec import calibrated
from experiment import training
from learner import load_model
from models import scaled
from seal_forecasts import neural

ROLES = ("body", "support")


def inventory(checkpoints):
    with (HERE.parent/"checkpoints.csv").open() as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 36 or rows[0]["role"] != "pilot":
        raise ValueError("unexpected inventory")
    for row in rows:
        digest = sha256((checkpoints/row["checkpoint"]).read_bytes()).hexdigest()
        if digest != row["sha256"]:
            raise ValueError("checkpoint failed verification " + row["checkpoint"])
    return rows


def parameters(net, reader):
    params = {k: v.numpy() for k, v in net.state_dict().items() if not k.startswith("teacher.")}
    d = params["predictor.4.bias"].size
    params["intercept"] = reader(np.zeros((1, d)))[0]
    params["reader"] = reader(np.eye(d))-params["intercept"]
    return params


def verify(net, reader):
    bundle = parameters(net, reader)
    _, _, x, grad = neural(net, reader)
    for role, u, g in (("body", x[:, 0], grad[:, 0]),
                       ("support", x[:, 1:].reshape(-1, 64), grad[:, 1:].reshape(-1, 3, 64))):
        codec = calibrated(u, g)["response", 32]
        for field in ("mean", "axes", "sd", "widths"):
            bundle[role+"_"+field] = getattr(codec, field)
    pilot = load()
    if set(bundle) != set(pilot):
        raise ValueError("unexpected export")
    for key in pilot:
        np.testing.assert_array_equal(pilot[key], bundle[key], err_msg=key)
    return len(pilot)


def axes(x):
    center = x.mean(axis=0)
    z = x-center
    _, s, v = np.linalg.svd(z, full_matrices=False)
    if s[5] < 1e-10*s[0]:
        raise ValueError("insufficient rank")
    proj = z @ v[:6].T
    pivots = np.abs(proj).argmax(0)
    orient = np.sign(proj[pivots, np.arange(6)])
    sd = s[:6]/np.sqrt(len(z))
    coords = proj*orient/s[:6]
    basis = (sd*orient)[:, None]*v[:6]
    diag = dict(relative_gaps=(1-s[1:7]/s[:6]).tolist(), pivots=pivots.tolist())
    return center, basis, coords, diag


def inputs(params):
    return {r: [params[role+"_center"] + r*SIGNS @ params[role+"_basis"]
                for role in ROLES] for r in RADII}


def prepare(checkpoints, output):
    torch.set_num_threads(1)
    rows = inventory(checkpoints)
    output.mkdir(parents=True, exist_ok=True)
    # All calls below see the same cached original 1,152 training families.
    x, y = training()
    meta = dict(train_inputs=sha256(x.tobytes()).hexdigest(),
                train_targets=sha256(y.tobytes()).hexdigest(),
                protocol=sha256((HERE/"TRANSFER.md").read_bytes()).hexdigest(), fits=[])
    ref = {}
    for row in rows:
        name, seed = row["model"], int(row["seed"])
        net, reader = load_model(checkpoints, name, seed)
        if row["role"] == "pilot":
            meta["exact_pilot_arrays"] = verify(net, reader)
        p = parameters(net, reader)
        z = net.encoder(scaled(x)).flatten(-2).numpy().astype(float)
        diag = {}
        for role, u in zip(ROLES, (z[:, 0], z[:, 1:].reshape(-1, 64))):
            center, basis, coords, info = axes(u)
            p[role+"_center"], p[role+"_basis"] = center, basis
            if row["role"] == "pilot":
                ref[role] = coords
            info["correlations"] = np.diag(coords.T @ ref[role]).tolist()
            diag[role] = info
        namefile = row["checkpoint"]
        np.savez(output/namefile, **p)
        record = select(p, inputs(p), 0, diagnostics=False)
        (output/(namefile+".json")).write_text(json.dumps(record, sort_keys=True))
        meta["fits"].append(dict(name=name, seed=seed, axes=diag,
                                 inputs=sha256((output/namefile).read_bytes()).hexdigest(),
                                 sealed=sha256((output/(namefile+".json")).read_bytes()).hexdigest(),
                                 policies={k: v["rules"] for k, v in record["policies"].items()}))
    meta["training_reconstructions"] = training.cache_info().misses
    if meta["training_reconstructions"] != 1:
        raise ValueError("unexpected training reconstruction")
    (output/"registry.json").write_text(json.dumps(meta, indent=2, allow_nan=False)+"\n")
    print("Verified", len(rows), "checkpoints and", meta["exact_pilot_arrays"], "pilot arrays.")
    print("Training reconstructions", meta["training_reconstructions"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.checkpoints, args.output)
