"""Score immutable forecasts. No scoring function is imported by the predictor."""
from argparse import ArgumentParser
import csv
import hashlib
from pathlib import Path
import numpy as np

import bound
from codec import ALLOCATIONS, RATES
from panels_capsule import ACTIONS, BLOCK, DONOR, N, PANELS, save
from experiment import design, outcomes
from dynamics import simulate

CANDIDATE = ("interventions", "response", 16)
STUDY = ("interventions", "sensor_jepa", "fixed", "jepa", "direct_both", "direct", "signed")
SIMPLE = ("kernel", "signed_kernel", "linear")
FIT_IDS = tuple(str(i) for i in range(1801, 1807))


def targets(panel, dt):
    mass, stiffness, tau, _ = design()
    law = np.arange(N) % 3 if panel[0] == "mixed" else np.full(N, 3)
    y = outcomes(*panel, dt=dt)
    # The donor changes only the body. The supports retain both their parameters.
    z = simulate(mass[DONOR, None, None], stiffness[..., None], tau[..., None], ACTIONS,
                 law[:, None, None], dt=dt)
    return np.concatenate([y[:, 0]-y[:, 1], z[:, 0]-z[:, 1]])


def square(x):
    return float(np.mean(x*x))


def rms(x):
    return np.sqrt(square(x))


def measure(prediction, truth, original, path=True):
    """Average squared losses over fits, families and commands before rooting."""
    error = prediction-truth
    d = error[:, :N, :, 9]
    mean = d.mean(axis=-1, keepdims=True)
    change_error = error[:, N:, :, 9]-d
    return dict(rmse_mm=rms(d), first_mm=rms(d[:, :BLOCK]), second_mm=rms(d[:, BLOCK:]),
                common_mm=rms(mean), centered_mm=rms(d-mean),
                path_mm=rms(error[:, :N]) if path else "",
                forecast_shift_mm=rms((prediction-original)[:, :N, :, 9]),
                donor_mm=rms(error[:, N:, :, 9]),
                change_mm=rms(change_error), change_first_mm=rms(change_error[:, :BLOCK]),
                change_second_mm=rms(change_error[:, BLOCK:]))


def expected():
    for model in (*STUDY, *SIMPLE, "mechanics"):
        for seed in FIT_IDS if model in STUDY else ("",):
            yield model, seed, "full", 0
            for kind in (("parameters",) if model == "mechanics" else ALLOCATIONS):
                for b in RATES:
                    yield model, seed, kind, b


def read_predictions(folder, panel):
    with (folder/"predictions.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["panel"] == panel]
    found = {}
    for r in rows:
        key = (r["model"], r["seed"], r["allocation"], int(r["bits"]))
        if key in found or r["key"] != "_".join(map(str, (panel, *key))):
            raise ValueError(f"Invalid record {key}")
        y = np.load(folder/(r["key"]+".npy"), allow_pickle=False)
        if (hashlib.sha256(y.tobytes()).hexdigest() != r["sha256"]
                or y.shape != (2*N, 3, 25) or not np.isfinite(y).all()):
            raise ValueError(f"Invalid forecast {key}")
        found[key] = y
    if set(found) != set(expected()):
        raise ValueError("Missing or unexpected forecasts")
    grouped = {}
    for name, seed, kind, bits in expected():
        grouped.setdefault((name, kind, bits), []).append(found[name, seed, kind, bits])
    grouped["zero", "full", 0] = [np.zeros((2*N, 3, 25))]
    return {k: np.stack(v) for k, v in grouped.items()}


def comparisons(losses, panel):
    rng = np.random.default_rng(180012)
    ids = np.column_stack([rng.integers(b, b+BLOCK, (5000, BLOCK)) for b in (0, BLOCK)])
    candidate = losses[CANDIDATE]
    for key, alt in losses.items():
        name, kind, bits = key
        if key == CANDIDATE or (bits != 16 and key != ("interventions", "full", 0)):
            continue
        diff = (alt-candidate).mean(0)
        low, high = np.quantile(diff[ids].mean(1), [.025, .975])
        yield dict(panel=panel, model=name, allocation=kind, bits=bits,
                   reference_rmse_mm=np.sqrt(alt.mean()),
                   reduction=1-np.sqrt(candidate.mean()/alt.mean()),
                   gain_mm2=diff.mean(), first_mm2=diff[:BLOCK].mean(),
                   second_mm2=diff[BLOCK:].mean(), lo_mm2=low, hi_mm2=high)


def stable_rates(summary):
    by_key = {(r["panel"], r["model"], r["allocation"], r["bits"]): r for r in summary}
    for model, kind in sorted({(r["model"], r["allocation"]) for r in summary if r["bits"]}):
        ratios = {}
        for rate in RATES:
            ratios[rate] = max(by_key[p, model, kind, rate][block] /
                               by_key[p, model, "full", 0][block]
                               for p, _ in PANELS for block in ("first_mm", "second_mm"))
        valid = [b for b in RATES if all(ratios[j] <= 1.05 for j in RATES if j >= b)]
        yield dict(model=model, allocation=kind, first_stable_bits=min(valid, default=""),
                   **{f"worst_ratio_{b}": r for b, r in ratios.items()})


def run(folder, dest):
    dest.mkdir(exist_ok=True, parents=True)
    scores, fits, contrasts, checks = [], [], [], []
    for panel in PANELS:
        predictions = read_predictions(folder, panel[0])
        y = targets(panel, .002)
        drift = abs(y-targets(panel, .001))
        if np.max(drift[..., 9]) >= .01:
            raise ValueError("Bad numerical refinement")
        for group, d in zip(("original", "donor"), np.split(drift, 2), strict=True):
            checks.append(dict(panel=panel[0], assignment=group,
                               max_200_mm=d[..., 9].max(), max_path_mm=d.max()))
        losses = {}
        for key, a in predictions.items():
            name, kind, bits = key
            ref = predictions[name, "full", 0]
            meta = dict(panel=panel[0], model=name, allocation=kind, bits=bits)
            scores.append(dict(**meta, **measure(a, y, ref, name != "signed")))
            losses[key] = np.mean(((a[:, :N, :, 9]-y[:N, :, 9])**2), axis=-1)
            if name in STUDY:
                for seed, row, r in zip(FIT_IDS, a, ref, strict=True):
                    m = measure(row[None], y, r[None], name != "signed")
                    fits.append(dict(**meta, seed=seed, rmse_mm=m["rmse_mm"],
                                     first_mm=m["first_mm"], second_mm=m["second_mm"],
                                     change_mm=m["change_mm"], forecast_shift_mm=m["forecast_shift_mm"]))
        contrasts.extend(comparisons(losses, panel[0]))
    for name, rows in (("scores", scores), ("fits", fits), ("contrasts", contrasts),
                       ("numerics", checks), ("rates", stable_rates(scores))):
        save(dest/(name+".csv"), rows)
    bound.run(dest)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("forecasts", type=Path)
    cli.add_argument("destination", type=Path)
    args = cli.parse_args()
    run(args.forecasts, args.destination)
