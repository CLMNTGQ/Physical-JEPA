"""Capped joint degree with a common product mask across nine commands/settings.

Use the canonical low-bit-first packets from opening.write. The cells are
radius-major, then speed. No source-model weights are used at query time.
"""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from coverage_audit import (ACTIONS, B, DEGREES, FULL, HERE, S, Z, blocks,
                            characters, fibers, grid, load, monomials, scores)
from packets import RADII, values
from model import unpack

SETTINGS = [(r, k) for r in RADII for k in range(3)]
KEYS = [()]+monomials(5, 5)
H = characters(KEYS[1:])
I, J = np.where(np.add.outer(DEGREES, DEGREES) <= 4)
A, D = DEGREES[I], DEGREES[J]
Q = (A <= 2) & (D <= 2)
COMMON = Q & (A+D < 4)
EXCHANGE = COMMON | ((A+D == 4) & (np.minimum(A, D) == 1))
STATIC = dict(quadratic=Q, exchange=EXCHANGE, total_four=np.ones(len(Q), bool))
NBYTES = (int((~COMMON).sum())+7)//8
FEATURES = H[:, I][:, None, :]*H[:, J][None, :, :]


def calibrate(observed, copy=None, *, design=FULL):
    """Use only the 512 observed packet means in each setting."""
    y = np.asarray(observed, dtype=float)
    if y.shape != (9, int(FULL.sum())) or not np.isfinite(y).all():
        raise ValueError("nine vectors of observed pair means required")
    if design is not FULL:
        where = np.asarray(design)
        if where.shape != FULL.shape or where.dtype != bool or where.sum() != FULL.sum():
            raise ValueError("invalid design")
        x = FEATURES[where]
        if not np.array_equal(x.T @ x, len(x)*np.eye(len(Q))):
            raise ValueError("the candidate products are aliased")
    c = (y @ FEATURES[design])/FULL.sum()
    energy = np.sum(c**2, axis=0)*(D > 0)
    optional = np.flatnonzero(~COMMON)
    order = optional[np.argsort(-energy[optional], kind="stable")]
    masks = STATIC.copy()
    for k in (100, 99):
        mask = COMMON.copy()
        mask[order[:k]] = True
        masks["select_"+str(k)] = mask
    if copy is not None:
        if copy.shape != Q.shape or copy.dtype != bool or copy.sum() != 255 or not copy[COMMON].all():
            raise ValueError("copy requires a Select 99 mask")
        masks["copy_99"] = copy.copy()
    return c, masks


def encode(c, mask, variant):
    if variant in STATIC:
        if not np.array_equal(mask, STATIC[variant]):
            raise ValueError("invalid static mask")
        prefix = b""
    else:
        if not mask[COMMON].all():
            raise ValueError("missing core term")
        prefix = np.packbits(mask[~COMMON], bitorder="little").tobytes()
    return prefix+np.asarray(c[:, mask], dtype="<f4").tobytes()


def decode(raw, variant):
    if variant in STATIC:
        mask = STATIC[variant].copy()
    else:
        sizes = dict(select_99=255, select_100=256, copy_99=255)
        if variant not in sizes or len(raw) < NBYTES:
            raise ValueError("invalid mask format")
        bits = np.unpackbits(np.frombuffer(raw[:NBYTES], dtype="u1"), bitorder="little")
        mask = COMMON.copy()
        n = len(mask)-int(mask.sum())
        mask[~COMMON] = bits[:n]
        if mask.sum() != sizes[variant] or bits[n:].any():
            raise ValueError("invalid mask cardinality or padding")
        raw = raw[NBYTES:]
    if len(raw) != 4*len(SETTINGS)*mask.sum():
        raise ValueError("invalid data length")
    c = np.frombuffer(raw, dtype="<f4").reshape(len(SETTINGS), -1).astype(float)
    if not np.isfinite(c).all():
        raise ValueError("nonfinite coefficients")
    return c, mask


class ProductReader(nn.Module):
    """One scalar per query from two packet bytes, radius index and speed index."""

    def __init__(self, raw, variant="select_99"):
        super().__init__()
        c, mask = decode(raw, variant)
        # Index 10 supplies a constant factor. The index table is derived from the mask.
        terms = [KEYS[i]+tuple(k+5 for k in KEYS[j]) for i, j in zip(I[mask], J[mask])]
        self.register_buffer("indices", torch.tensor([s+(10,)*(4-len(s)) for s in terms]))
        self.register_buffer("weights", torch.from_numpy(c))

    def forward(self, body, support, radius_index, speed_index):
        n = len(body)
        for k in (radius_index, speed_index):
            if k.shape != (n,) or k.dtype != torch.long or not ((k >= 0) & (k < 3)).all():
                raise ValueError("supply one integer per row between zero and two")
        if len(support) != n:
            raise ValueError("expected equally many bodies and supports")
        x = torch.cat((unpack(body, 5), unpack(support, 5)), dim=1)
        x = torch.cat((x, torch.ones_like(x[:, :1])), dim=1)
        return (x[:, self.indices].prod(-1)*self.weights[3*radius_index+speed_index]).sum(1)


def pack_tables(tables):
    a, b = fibers(B), fibers(S)
    return np.array([blocks(tables[setting]["scalar"][:, :, 0], a, b) for setting in SETTINGS])


def build(raw, copy=None):
    """Seal the deployment parameters before scoring. Do not retain source tables."""
    means = raw.mean((2, 4))
    c, masks = calibrate(means[:, FULL].copy(), copy)
    return {name: encode(c, mask, name) for name, mask in masks.items()}


def evaluate(raw, readers, model, seed):
    summary, rows = {}, []
    for arm, payload in readers.items():
        c, mask = decode(payload, arm)
        pred = (c @ FEATURES[:, :, mask].reshape(1024, -1).T).reshape(9, 32, 32)
        vals = [scores(t, t.mean((1, 3)), y) for t, y in zip(raw, pred, strict=True)]
        for (r, k), result in zip(SETTINGS, vals, strict=True):
            rows.append([model, seed, arm, r, float(ACTIONS[k]), result["held_signed"],
                         result["held_double"], result["observed_mean"]])
        info = dict(coefficients=int(mask.sum()), bytes=len(payload),
                    sha256=sha256(payload).hexdigest(),
                    mask=payload[:NBYTES].hex() if arm not in STATIC else None)
        for metric in ("held_signed", "held_double"):
            info[metric] = float(np.sqrt(np.mean([r[metric]**2 for r in vals])))
        summary[arm] = info
    return dict(model=model, seed=seed, results=summary), rows


def summary(fits, decision=False):
    out = {}
    for arm in fits[0]["results"]:
        data = {}
        for metric in ("held_signed", "held_double"):
            a = np.array([f["results"][arm][metric] for f in fits])
            b = np.array([f["results"]["quadratic"][metric] for f in fits])
            data[metric] = dict(rmse=float(np.sqrt(np.mean(a*a))),
                                reduction=float(1-np.linalg.norm(a)/np.linalg.norm(b)),
                                by_seed=(1-a/b).tolist(), wins=int((a < b).sum()))
        if decision:
            if len(fits) != 5:
                raise ValueError("decision applies only to the five additional fits")
            data["passed"] = bool(data["held_signed"]["reduction"] >= .05 and
                                  data["held_signed"]["wins"] >= 4 and
                                  data["held_double"]["reduction"] >= 0)
        out[arm] = data
    return out


def run(cache=None):
    raw = pack_tables(grid(load())[0])
    pilot, rows = evaluate(raw, build(raw), "pilot", 1801)
    report = dict(protocol_sha256=sha256((HERE/"BUDGET.md").read_bytes()).hexdigest(),
                  pilot=pilot)
    if cache is None:
        return report, rows
    from crossfit import read_fit
    registry = (cache/"registry.json").read_bytes()
    if registry != (HERE/"registry.json").read_bytes():
        raise ValueError("cache metadata mismatch")
    fits = []
    copy = None
    for item in json.loads(registry)["fits"]:
        model, seed = item["name"], item["seed"]
        p, inputs, _ = read_fit(cache, item)
        tables = {(r, k): values(p, *inputs[r], k) for r, k in SETTINGS}
        raw = pack_tables(tables)
        fits_main = model == "interventions"
        sealed = build(raw, copy if fits_main else None)
        if fits_main and seed == 1801:
            copy = decode(sealed["select_99"], "select_99")[1]
        fit, detail = evaluate(raw, sealed, model, seed)
        fits.append(fit)
        rows.extend(detail)
    test = [f for f in fits if f["model"] == "interventions" and f["seed"] != 1801]
    controls = sorted({f["model"] for f in fits}-{"interventions"})
    report.update(fits=fits, transfer=summary(test, decision=True),
                  controls={k: summary([f for f in fits if f["model"] == k]) for k in controls})
    return report, rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result, records = run(args.cache)
    args.out.mkdir(exist_ok=True, parents=True)
    stem = "budget" if args.cache else "pilot_budget"
    (args.out/(stem+".json")).write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    with (args.out/(stem+".csv")).open("w") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["model", "seed", "reader", "radius", "speed", "signed_rmse",
                         "double_rmse", "calibration_mean_rmse"])
        writer.writerows(records)
