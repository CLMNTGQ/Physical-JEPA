"""Evaluate changes in command gaps from independently archived endpoint forecasts."""

import argparse
import csv
from pathlib import Path

import numpy as np
from common import ARMS, FIT, LOADS, ROOT, TILES, bank, key, lower, save

PAIRS = np.triu_indices(8, k=1)
BASES = ("zero", "ridge", "direct_xy")


def components(x):
    """Last four axes are payload, tile, launch and action."""
    if x.ndim < 4 or x.shape[-4] != 3 or x.shape[-1] != 8 or not np.isfinite(x).all():
        raise ValueError("Expected finite effects for three loads and eight commands")
    common = x.mean(axis=-1, keepdims=True)
    gaps = x[..., PAIRS[0]] - x[..., PAIRS[1]]
    np.testing.assert_allclose(
        (x ** 2).mean(-1), common[..., 0] ** 2 + 7 / 16 * (gaps ** 2).mean(-1),
        atol=1e-10, rtol=1e-12
    )
    load = gaps[..., -1:, :, :, :] - gaps[..., :1, :, :, :]
    return {"effect": x, "common": common, "action_gap": gaps, "load_gap": load}


def powers(x):
    first, second = np.moveaxis(x, -2, 0)
    cross = (first * second).mean()
    variation = ((first - second) ** 2).mean() / 2
    power = (x ** 2).mean()
    np.testing.assert_allclose(cross + variation, power, atol=1e-10)
    return power, cross, variation


def repeatability(x):
    power, cross, variation = powers(x)
    return dict(power_mm2=power, repeat_product_mm2=cross, reset_variation_mm2=variation)


def effects(endpoints):
    """Compute signed changes only after prediction. Endpoints in mm."""
    x = endpoints[..., 0]
    return (x[:, :, :, :1] - x)[..., None, :]


def archive():
    data = bank(ROOT / "bank")
    # Matching commands reproduce the two constant paths. The other 14 switch commands.
    for i, a in enumerate(ARMS):
        np.testing.assert_array_equal(
            data["fork_xy"][FIT:, ..., i, a, :], data["xy"][FIT:, ..., a, :]
        )
    observed = data["xy"][FIT:, ..., 0].astype(float).swapaxes(2, 3) * 1000
    d = observed[:, :, :1] - observed
    np.testing.assert_array_equal(d[..., [0, 5]], 0)
    predictions = {"zero": np.zeros((1, 32, 3, 12, 1, 8))}
    for file in ("baseline", "jepa", "paired_jepa", "fixed_teacher", "direct_xy"):
        with np.load(ROOT / "results" / f"{file}.npz", allow_pickle=False) as bundle:
            for name, xy in bundle.items():
                shape = (1 if name == "ridge" else 5, 32, 3, 12, 8, 2)
                if xy.shape != shape:
                    raise ValueError(name)
                predictions[name] = effects(xy)
    return d, predictions


def rms(x):
    return np.sqrt((x * x).mean())


def gains(losses, name, grid=False):
    """Average squared losses over seeds, keeping families paired."""
    scores = {}
    for ref in BASES:
        improvement = losses[ref].mean(0) - losses[name].mean(0)
        if not grid:
            improvement = improvement.mean((1, 2))
        scores[ref + "_minus_model_mm2"] = improvement.mean(0)
        scores[ref + "_lower_mm2"] = lower(improvement)
    return scores


def analyze(out):
    observed, pred = archive()
    targets = components(observed)
    with (ROOT / "results/summary.csv").open() as f:
        previous = {
            r["model"]: float(r["rmse_mm"]) for r in csv.DictReader(f) if r["actions"] == "all"
        }
    if previous.keys() != pred.keys():
        raise ValueError("Missing or unexpected forecast")
    losses = {t: {} for t in targets}
    fits, summaries, grid, pairs = [], [], [], []
    for model, p in pred.items():
        np.testing.assert_array_equal(p[:, :, :, 0], 0)
        forecasts = components(p)
        errors = components(p - observed[None])
        for t, err in errors.items():
            np.testing.assert_allclose(err, forecasts[t] - targets[t], atol=1e-10)
            losses[t][model] = (err ** 2).mean((-1, -2))
            fit_rmse = np.sqrt(losses[t][model].mean((1, 2, 3)))
            if t == "effect":
                np.testing.assert_allclose(fit_rmse.mean(), previous[model], rtol=1e-8)
            for i, value in enumerate(fit_rmse):
                fits.append(dict(target=t, model=model, seed=62181 + i if len(p) > 1 else "",
                                 rmse_mm=value, forecast_rms_mm=rms(forecasts[t][i])))
        for j, (a, b) in enumerate(zip(*PAIRS)):
            pair = targets["action_gap"][..., j:j + 1]
            pairs.append(dict(
                a=a, b=b, model=model, measured_rms_mm=rms(pair),
                forecast_rms_mm=np.mean([rms(u[..., j]) for u in forecasts["action_gap"]]),
                rmse_mm=np.mean([rms(u[..., j]) for u in errors["action_gap"]]),
                **repeatability(pair)
            ))
    for t, y in targets.items():
        for model, loss in losses[t].items():
            rows = [r for r in fits if r["target"] == t and r["model"] == model]
            summaries.append(dict(
                target=t, model=model, measured_rms_mm=rms(y),
                forecast_rms_mm=np.mean([r["forecast_rms_mm"] for r in rows]),
                rmse_mm=np.mean([r["rmse_mm"] for r in rows]),
                mse_mm2=loss.mean(), **repeatability(y), **gains(losses[t], model)
            ))
            if t == "action_gap":
                stats = gains(losses[t], model, grid=True)
                for l, k in np.ndindex(len(LOADS), len(TILES)):
                    grid.append(dict(
                        **key(l, k), model=model,
                        rmse_mm=np.sqrt(loss[:, :, l, k].mean(1)).mean(),
                        **{name: value[l, k] for name, value in stats.items()}
                    ))
    out.mkdir(exist_ok=True, parents=True)
    for name, rows in (("summary", summaries), ("fits", fits), ("grid", grid), ("pairs", pairs)):
        save(out / (name + ".csv"), rows)


def capture(model, histories):
    """Observe predicted codes immediately before each command-specific reader."""
    saved = []

    def record(module, inputs, output):
        saved.append(output.detach().numpy().copy())

    handle = model.net.predictor.register_forward_hook(record)
    try:
        # Keep each candidate tile in a separate call, as in infer.verify.
        xy = np.stack([
            model(histories[:, :, k].reshape(-1, 3, 3, 2, 8, 20)).reshape(32, 3, 8, 2)
            for k in range(12)
        ], axis=2)
    finally:
        handle.remove()
    codes = np.stack(saved, axis=1).reshape(32, 3, 12, 1, 8, 32)
    return codes, xy


def latent_effects(codes):
    # family, load, tile, launch, command, coordinate -> coordinate after family
    z = np.moveaxis(codes.astype(float), -1, 1)
    return components(z[:, :, :, :1] - z)


def before_reader(cache, assets, jobs):
    """Post hoc diagnostic. Never concatenate codes across teachers."""
    import torch
    from infer import Forecast
    from readout import representations, verified
    from source_audit import inputs
    from teacher_replay import SEEDS

    torch.set_num_threads(1)
    histories = inputs()
    forecasts = {}
    with np.load(ROOT / "results/paired_jepa.npz") as bundle:
        for i, seed in enumerate(SEEDS):
            model = Forecast(ROOT / "weights" / f"paired-{seed}.npz")
            codes, xy = capture(model, histories)
            np.testing.assert_allclose(xy, bundle["paired_jepa"][i], atol=1e-4, rtol=0)
            forecasts[seed] = codes

    # Load verified futures only once all source-only forecasts have been saved.
    future = verified(cache, assets, jobs)
    for name, seed, codes, _ in representations(future):
        if name != "teacher":
            continue
        truth = latent_effects(codes.swapaxes(2, 3))
        pred = latent_effects(forecasts[seed])
        for t, y in truth.items():
            zero = np.mean(y ** 2)
            error = np.mean((y - pred[t]) ** 2)
            _, product, _ = powers(y)
            yield dict(target=t, seed=seed, teacher_power=zero, forecast_power=np.mean(pred[t] ** 2),
                       error_power=error, repeat_product=product, repeat_fraction=product / zero,
                       rms_ratio=rms(pred[t]) / rms(y), gain_fraction=1 - error / zero)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for the archive checks")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--cache", type=Path)
    source.add_argument("--assets", type=Path)
    parser.add_argument("--jobs", type=int, default=2)
    options = parser.parse_args()
    analyze(options.out)
    if options.cache is not None or options.assets is not None:
        save(options.out / "latent.csv", before_reader(options.cache, options.assets, options.jobs))
