"""Intervene on the candidate command of the frozen historical JEPA only."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from action_contrasts import capture, components, effects, latent_effects, rms
from common import FIT, ROOT, bank, bootstrap, save
from infer import Forecast
from readout import representations, verified
from source_audit import inputs
from teacher_replay import SEEDS

SHIFTS = tuple(f"shift_{k}" for k in range(1, 8))
FULL = "paired_jepa"


def remap(k):
    """Replace only the final three (candidate command) channels of the predictor input."""
    def edit(module, args):
        x, = args
        cmd = x[..., -3:]
        return (torch.cat((x[..., :-3], cmd.roll(-k, dims=-2)), dim=-1),)
    return edit


def route(model, z, anchor, shift=0, flat_predictor=False, flat_reader=False):
    """Preserve each nominal command endpoint even when replacing a matrix or input."""
    if flat_predictor and shift:
        raise ValueError("Choose one predictor intervention")
    residual = np.roll(z - anchor, -shift, axis=-2)
    if flat_predictor:
        residual = residual.mean(-2, keepdims=True)
    reader = model.reader.mean(0, keepdims=True) if flat_reader else model.reader
    z_out = anchor + residual
    base = np.einsum("aj,ajk->ak", anchor, model.reader) + model.offset
    xy = base + np.einsum("...aj,ajk->...ak", residual, reader)
    mm = (model.center + xy.astype("f") * model.scale).astype(float) * 1000.
    return z_out, mm


def intervene(model, histories):
    z, original = capture(model, histories)
    z = z[..., 0, :, :].astype(float)
    nominal = np.broadcast_to(model.mean, histories.shape)
    anchor = capture(model, nominal)[0][0, 0, 0, 0].astype(float)
    variants = {FULL: route(model, z, anchor),
                "mean_predictor": route(model, z, anchor, flat_predictor=True),
                "mean_reader": route(model, z, anchor, flat_reader=True),
                "mean_both": route(model, z, anchor, flat_predictor=True, flat_reader=True)}
    np.testing.assert_allclose(variants[FULL][1], original, rtol=0, atol=1e-4)
    for k, name in enumerate(SHIFTS, 1):
        # The predictor acts independently on each command. Test that equivalence
        # on every history, then express the intervention as a permutation.
        hook = model.net.predictor.register_forward_pre_hook(remap(k))
        try:
            actual, _ = capture(model, histories)
        finally:
            hook.remove()
        np.testing.assert_allclose(actual[..., 0, :, :], np.roll(z, -k, -2), rtol=0, atol=1e-6)
        variants[name] = route(model, z, anchor, shift=k)
    return variants


def family(x):
    return np.square(x).reshape(len(x), -1).mean(1)


def metrics(truth, xy=None):
    """Per-family squared losses. The reference occurs in every ordinary endpoint pair."""
    observed = truth[:, :, :1, ..., 0] - truth[..., 0]
    target = components(observed)
    pred = np.zeros_like(observed) if xy is None else effects(xy[None])[0]
    np.testing.assert_array_equal(pred[:, :, 0], 0.)
    for t, x in components(pred).items():
        yield t, family(x - target[t]), family(x)
    if xy is not None:
        err = xy[:, :, :, None] - truth
        yield "xy", .5 * (family(err) + family(err[:, :, :1])), None


def contrasts(loss, matching, weights):
    paired = loss - matching
    lo, hi = np.quantile(weights @ paired, [.025, .975])
    return dict(minus_intact_mm2=paired.mean(), low_mm2=lo, high_mm2=hi,
                block320_minus_mm2=paired[:16].mean(), block336_minus_mm2=paired[16:].mean())


def physical(predictions, out):
    truth = bank(ROOT / "bank")["xy"][FIT:].astype(float).swapaxes(2, 3) * 1000.
    entries = {"zero": [None]}
    for f, name in (("baseline", "ridge"), ("direct_xy", "direct_xy")):
        with np.load(ROOT / "results" / f"{f}.npz", allow_pickle=False) as data:
            entries[name] = data[name]
    for name in predictions[SEEDS[0]]:
        entries[name] = [predictions[s][name][1] for s in SEEDS]
    values = {}
    for model, runs in entries.items():
        for i, xy in enumerate(runs):
            for target, loss, power in metrics(truth, xy):
                if target == "action_gap" and model == "mean_both":
                    np.testing.assert_allclose(np.sqrt(power), 0., atol=1e-4)
                seed = SEEDS[i] if len(runs) > 1 else ""
                values[model, target, seed] = loss, power
    # Average the errors of seven assignments, never the predictions.
    for seed in SEEDS:
        for target in ("effect", "common", "action_gap", "load_gap", "xy"):
            losses, powers = zip(*(values[name, target, seed] for name in SHIFTS))
            values["wrong", target, seed] = (np.mean(losses, 0),
                                             None if target == "xy" else np.mean(powers, 0))

    summary, fits, grouped = [], [], {}
    for (model, target, seed), (loss, power) in values.items():
        fits.append(dict(model=model, target=target, seed=seed, rmse_mm=np.sqrt(loss.mean()),
                         forecast_rms_mm="" if power is None else np.sqrt(power.mean())))
        grouped.setdefault((model, target), []).append(loss)
    weights = bootstrap()
    for (model, target), losses in grouped.items():
        rows = [r for r in fits if (r["model"], r["target"]) == (model, target)]
        pooled = np.mean(losses, axis=0)
        ref = np.mean(grouped[FULL, target], axis=0)
        summary.append(dict(model=model, target=target, mse_mm2=pooled.mean(),
                            rmse_mm=np.mean([r["rmse_mm"] for r in rows]),
                            forecast_rms_mm="" if target == "xy" else np.mean(
                                [r["forecast_rms_mm"] for r in rows]),
                            **contrasts(pooled, ref, weights)))

    # Verify original scores, including controls and the endpoint weighting.
    by_key = {(r["model"], r["target"]): r["rmse_mm"] for r in summary}
    with (ROOT / "action_contrasts/summary.csv").open() as f:
        for row in csv.DictReader(f):
            key = row["model"], row["target"]
            if key in by_key:
                np.testing.assert_allclose(by_key[key], float(row["rmse_mm"]), atol=1e-6)
    with (ROOT / "results/summary.csv").open() as f:
        for row in csv.DictReader(f):
            key = row["model"], "xy"
            if row["actions"] == "all" and key in by_key:
                np.testing.assert_allclose(by_key[key], float(row["xy_rmse_mm"]), atol=1e-6)
    save(out / "summary.csv", summary)
    save(out / "fits.csv", fits)


def patterns(predictions):
    """Post hoc check. Equal forecast RMS need not imply the same gap pattern."""
    for seed, variants in predictions.items():
        def gaps(name):
            return components(effects(variants[name][1][None]))["action_gap"]
        intact = gaps(FULL)
        for name in ("mean_predictor", "mean_reader"):
            x = gaps(name)
            yield dict(seed=seed, model=name, gap_difference_rms_mm=rms(intact - x),
                       gap_cosine=np.mean(intact * x) / (rms(intact) * rms(x)))


def latent(predictions, cache):
    with (ROOT / "action_contrasts/latent.csv").open() as stream:
        old = {(int(r["seed"]), r["target"]): float(r["gain_fraction"])
               for r in csv.DictReader(stream)}
    for encoder, seed, codes, _ in representations(verified(cache, None, 1)):
        if encoder != "teacher":
            continue
        truth = latent_effects(codes.swapaxes(2, 3))
        for name in (FULL, "mean_predictor", *SHIFTS):
            pred = latent_effects(predictions[seed][name][0][:, :, :, None])
            for t, y in truth.items():
                gain = 1 - np.mean((y - pred[t]) ** 2) / np.mean(y ** 2)
                if name == FULL:
                    np.testing.assert_allclose(gain, old[seed, t], atol=1e-8)
                yield dict(model=name, target=t, seed=seed, teacher_power=np.mean(y ** 2),
                           forecast_rms_ratio=rms(pred[t]) / rms(y), gain_fraction=gain)


def run(cache, out):
    torch.set_num_threads(1)
    histories = inputs()
    predictions = {}
    with np.load(ROOT / "results/paired_jepa.npz") as archive:
        for i, seed in enumerate(SEEDS):
            model = Forecast(ROOT / "weights" / f"paired-{seed}.npz")
            predictions[seed] = intervene(model, histories)
            np.testing.assert_allclose(predictions[seed][FULL][1], archive[FULL][i],
                                       rtol=0, atol=1e-4)
    out.mkdir(exist_ok=True, parents=True)
    physical(predictions, out)
    if cache is not None:
        save(out / "latent.csv", latent(predictions, cache))
    save(out / "patterns.csv", patterns(predictions))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable archive assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path, help="Verified futures for latent diagnostics")
    opts = parser.parse_args()
    run(opts.cache, opts.out)
