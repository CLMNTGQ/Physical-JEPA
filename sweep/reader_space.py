"""Recompute the adapter with Cholesky solves and split its error along the frozen reader."""
import argparse
import csv
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from common import FIT, ROOT, bank, save
from infer import Forecast
from readout import verified
from source_audit import inputs
from teacher_replay import SEEDS


def recover(h, z, t, y):
    """Independent derivation with explicit train rows, no calls to the primary fitting code."""
    all_forecasts = {"frozen": z.copy(), "zero": np.zeros_like(z)}
    control = np.empty_like(y[:, :, :, 0])
    for mass in range(3):
        for start in [0, 16]:
            train = [(f, m) for f in range(32) if not start <= f < start + 16
                     for m in range(3) if m != mass]
            i, j = np.asarray(train).T
            held = (slice(start, start + 16), mass)
            kernels = []
            for edge in [2, 0]:
                a = h[i, j, :, :, edge, 1].astype(float).reshape(384, -1)
                b = h[held][:, :, :, edge, 1].astype(float).reshape(192, -1)
                scale = a.std(0)
                scale[scale == 0] = 1.
                ref = a.mean(0)
                a, b = (a - ref) / scale, (b - ref) / scale
                if edge == 2:
                    a -= np.repeat(a.reshape(32, 12, -1).mean(1), 12, axis=0)
                kernels.append((a @ a.T / a.shape[1], b @ a.T / a.shape[1]))
            (f, ftest), (u, utest) = kernels
            def smoother(k, ktest):
                L = np.linalg.cholesky(k + .05 * np.eye(384))
                return np.linalg.solve(L.T, np.linalg.solve(L, ktest.T)).T
            w = smoother(f * (1 + u), ftest * (1 + utest))
            wa = smoother(f, ftest)
            endpoints = y[i, j].mean(axis=2)
            centered = endpoints - endpoints.mean(1, keepdims=True)
            control[held] = (w @ centered.reshape(384, 16)).reshape(16, 12, 8, 2)
            residual = t[i, j] - z[i, j, :, None]
            residual -= residual.mean(1, keepdims=True)
            a, b = residual.reshape(384, 2, 256).transpose(1, 0, 2)
            avg, noise = (a + b) / 2, (a - b) / 2
            def basis(sign):
                e, v = np.linalg.eigh(avg.T @ avg + sign * (noise.T @ noise))
                assert e[-8] > 0
                return v[:, -8:]
            cross, var = basis(-1), basis(1)
            raw = w @ avg
            roll = np.roll(avg.reshape(32, 12, -1), 1, 1).reshape(384, -1)
            for name, patch in dict(repeat=raw @ cross @ cross.T,
                                    variance=raw @ var @ var.T, full=raw,
                                    shifted=w @ roll @ cross @ cross.T,
                                    additive=wa @ avg @ cross @ cross.T).items():
                if name not in all_forecasts:
                    all_forecasts[name] = z.copy()
                all_forecasts[name][held] += patch.reshape(16, 12, 8, 32)
    return all_forecasts, control


def measure(pred, true, xy, y, reader):
    # Evaluate by enumerating every unordered action pair.
    err = xy[:, :, :, None] - y
    d = err[:, :, :1, :, :, 0] - err[..., 0]
    scores = dict(effect_mm=np.sqrt(np.mean(d ** 2)),
                  actions_mm=np.sqrt(np.mean([np.mean((d[..., a] - d[..., b]) ** 2)
                                               for a, b in combinations(range(8), 2)])),
                  xy_mm=np.sqrt(.5 * (np.mean(err ** 2) + np.mean(err[:, :, 0] ** 2))))
    audit = {}
    if pred is not None:
        latent = pred[:, :, :, None] - true
        latent = latent[:, :, :1] - latent
        scores["latent"] = np.sqrt(np.mean(latent ** 2))
        u = reader / np.linalg.norm(reader, axis=-1, keepdims=True)
        parallel = (latent * u).sum(-1, keepdims=True) * u
        audit = dict(total=np.mean(latent ** 2), parallel=np.mean(parallel ** 2),
                     orthogonal=np.mean((latent - parallel) ** 2))
        np.testing.assert_allclose(audit["parallel"] + audit["orthogonal"], audit["total"])
    return scores, audit


@torch.no_grad()
def verify(traces, scores, out):
    torch.set_num_threads(1)
    h = inputs()
    y = bank(ROOT / "bank")["xy"][FIT:].astype(float).swapaxes(2, 3) * 1000
    with scores.open() as f:
        expected = {(r["model"], r["seed"], r["metric"]): float(r["rmse"])
                    for r in csv.DictReader(f)}
    rows = []
    for n, seed in enumerate(SEEDS):
        model = Forecast(ROOT / "weights" / f"paired-{seed}.npz")
        x = ((traces - model.mean) / model.std).reshape(-1, 8, 160)
        t = model.net.teacher(torch.from_numpy(x)).numpy().astype(float)
        t = t.reshape(32, 3, 2, 12, 8, 32).swapaxes(2, 3)
        codes = []
        for tile in range(12):
            sources = ((h[:, :, tile] - model.mean) / model.std).reshape(96, 3, 3, 320)
            commands = np.tile(model.source_commands[None], (96, 1, 1, 1))
            source = torch.from_numpy(np.concatenate([sources, commands], axis=3))
            codes.append(model.net(source)[0].numpy().astype(float).reshape(32, 3, 8, 32))
        forecasts, supervised = recover(h, np.stack(codes, axis=2), t, y)
        with np.load(ROOT / "results/direct_xy.npz") as direct:
            forecasts["direct_xy"] = None
            if n == 0:
                forecasts["supervised"] = None
            for name, pred in forecasts.items():
                if name == "supervised":
                    xy = supervised
                elif name == "direct_xy":
                    xy = direct["direct_xy"][n]
                elif name == "zero":
                    xy = np.zeros_like(supervised)
                else:
                    raw = np.einsum("...aj,ajk->...ak", pred, model.reader) + model.offset
                    xy = (model.center + raw.astype("f") * model.scale).astype(float) * 1000
                result, audit = measure(pred, t, xy, y, model.reader[:, :, 0])
                if name in ("supervised", "zero"):
                    del result["xy_mm"]
                for key, value in result.items():
                    target = expected.pop((name, "" if name == "supervised" else str(seed), key))
                    np.testing.assert_allclose(value, target, atol=1e-6, rtol=0.)
                if audit:
                    rows.append(dict(model=name, seed=seed, **audit))
    assert not expected
    save(out, rows)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--scores", type=Path, default=ROOT / "response/scores.csv")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    verify(verified(args.cache, None, 1), args.scores, args.out)
