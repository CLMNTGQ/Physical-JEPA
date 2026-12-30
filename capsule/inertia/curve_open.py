"""Freeze counterfactual curve predictions and a separate structural control."""
import csv
from pathlib import Path
import sys
import numpy as np
import torch

from curve import FunctionalCodec, responses, weighting, query
from reopen import (training, source, ACTIONS, SEEDS, METHODS, digest,
                    both_assignments, save, calibrated, load_model, neural, ridge, PANELS, N)
from codec import open_parameters, seal_parameters
from seal_forecasts import estimate

ROOT = Path(__file__).resolve().parent


def codecs(curves):
    for name in ("ordinary", "weighted"):
        w, gamma = weighting(curves, name == "weighted")
        # Only the variance allocation is used after changing the metric.
        q = calibrated(curves@w, np.zeros((len(curves), 3, curves.shape[1])))
        for b in (16, 32):
            yield name, b, FunctionalCodec(w, np.linalg.inv(w), q["variance", b]), gamma


def catalogue():
    result = {}
    for panel in PANELS:
        m = estimate(source(*panel)[:, 0], True)
        for rate in (16, 32):
            data = seal_parameters(m, True, rate)
            result[panel[0], rate] = open_parameters(data, True, rate)[:, 0], digest(data)
    return result


def run(models, previous, dest):
    torch.set_num_threads(1)
    dest.mkdir(exist_ok=True, parents=True)
    physical = catalogue()
    with (previous/"frozen.csv").open() as f:
        manifest = {r["key"]: r for r in csv.DictReader(f)}
    rows = []
    train = training()[0]
    for name in METHODS:
        for seed in SEEDS:
            raw = name == "sensor_jepa"
            net, reader = load_model(models, "interventions" if raw else name, seed)
            represent, _, x, grad = neural(net, reader, raw)
            bc = calibrated(x[:, 0], grad[:, 0])
            decode = (lambda a: a) if raw else ridge(x[:, 1:].reshape(-1, x.shape[-1]),
                                                     train[:, 1:].reshape(-1, 50))
            def evaluate_features(z):
                return responses(decode(z.reshape(-1, x.shape[-1])).reshape(-1, 2, 25))

            transforms = list(codecs(evaluate_features(x[:, 1:])))
            for panel in PANELS:
                mode = panel[0]
                z = represent(source(*panel))
                support_values = evaluate_features(z[:, 1:])
                for rule, b, codec, gamma in transforms:
                    packet = codec.seal(support_values)
                    restored = codec.open(packet).reshape(N, 2, -1)
                    body_packet = bc["response", b].seal(z[:, 0])
                    key = f"{mode}_{name}_{seed}_{b}"
                    with np.load(previous/(key+".npz"), allow_pickle=False) as archive:
                        values = dict(archive)
                    if digest(np.concatenate([a.ravel() for a in values.values()])) != manifest[key]["values_sha256"]:
                        raise ValueError("Mass proxy mismatch")
                    for arm, ratio, bh in (("proxy", values["ratio"], digest(body_packet)),
                                           ("catalogue", *physical[mode, b])):
                        mass, supports = both_assignments(ratio, restored)
                        y = query(supports, mass, ACTIONS)
                        pred = y[:, 0]-y[:, 1]
                        label = f"{key}_{rule}_{arm}"
                        np.save(dest/(label+".npy"), pred)
                        rows.append(dict(panel=mode, model=name, seed=seed, bits=b, rule=rule,
                                         arm=arm, key=label, gamma=gamma, body_sha256=bh,
                                         support_sha256=digest(packet), prediction_sha256=digest(pred)))
        print("Closed curves", name, flush=True)
    save(dest/"curve_hashes.csv", rows)


if __name__ == "__main__":
    run(*[Path(p) for p in sys.argv[1:]])
