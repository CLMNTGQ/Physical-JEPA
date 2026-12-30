"""Reopen the original packets without consulting the test laws or targets."""
import csv
from pathlib import Path
import sys
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from panels_capsule import ACTIONS, N, PANELS, both_assignments, save
from experiment import source, training
from learner import load_model, SEEDS
from models import ridge, squared
from seal_forecasts import neural, digest
from codec import calibrated
from mass import infer_training_ratio, predict

METHODS = ("interventions", "sensor_jepa", "fixed", "direct_both", "signed")
RATES = (0, 16, 32)
RULES = ("linear", "interpolate", "identity")


def proxy(train, ratio, query):
    """A stable sort makes the outcome deterministic in distance ties."""
    near = np.argsort(squared(query, train), axis=1, kind="stable")[:, :8]
    return ratio[near].mean(axis=-1)


def open_packets(h, bc, sc, rate):
    b = h[:, 0]
    s = h[:, 1:].reshape(2*N, -1)
    if rate == 0:
        return b, s, ""
    body, plate = bc["response", rate], sc["response", rate]
    pb, ps = body.seal(b), plate.seal(s)
    return body.open(pb), plate.open(ps), digest(np.concatenate([pb, ps]))


def estimate_components(models, method, seed, target, *, paired=False):
    raw = method == "sensor_jepa"
    net, reader = load_model(models, "interventions" if raw else method, seed)
    represent, _, x, grad = neural(net, reader, raw)
    bc = calibrated(x[:, 0], grad[:, 0])
    sc = calibrated(x[:, 1:].reshape(-1, x.shape[-1]), grad[:, 1:].reshape(-1, 3, x.shape[-1]))
    decode = (lambda a: a) if raw else ridge(x[:, 1:].reshape(-1, x.shape[-1]),
                                             training()[0][:, 1:].reshape(-1, 50))
    for panel in PANELS:
        h = represent(source(*panel))
        for rate in RATES:
            b, s, packet = open_packets(h, bc, sc, rate)
            ratio = proxy(x[:, 0], target, b)
            supports = decode(s).reshape(N, 2, 2, 25)
            if paired:
                yield panel[0], rate, decode(b).reshape(N, 2, 25), supports, packet
            else:
                yield panel[0], rate, ratio, supports, packet


def run(models, dest):
    torch.set_num_threads(1)
    dest.mkdir(exist_ok=True, parents=True)
    with (HERE.parent/"results/predictions.csv").open() as f:
        archive = {(r["panel"], r["model"], int(r["seed"]), int(r["bits"])): r["packet_sha256"]
                   for r in csv.DictReader(f)
                   if r["model"] in METHODS and r["allocation"] in ("response", "full")}
    mass = infer_training_ratio(*training())
    rows = []
    for method in METHODS:
        for seed in SEEDS:
            for panel, rate, ratio, supports, packet in estimate_components(models, method, seed, mass):
                if packet != archive[panel, method, seed, rate]:
                    raise RuntimeError("The original capsule changed")
                key = f"{panel}_{method}_{seed}_{rate}"
                b, s = both_assignments(ratio, supports)
                forecast = {}
                for rule in RULES:
                    y = predict(s, 1. if rule == "identity" else b, ACTIONS,
                                "linear" if rule == "identity" else rule)
                    forecast[rule] = y[:, 0]-y[:, 1]
                # All rows pass through the same freeze, before any scoring.
                values = dict(ratio=ratio, supports=supports, **forecast)
                np.savez(dest/(key+".npz"), **values)
                if rate == 0:
                    old = "full"
                else:
                    old = "response"
                label = f"{panel}_{method}_{seed}_{old}_{rate}"
                rows.append(dict(panel=panel, model=method, seed=seed, bits=rate, key=key,
                                 original=label, packet_sha256=packet,
                                 values_sha256=digest(np.concatenate([a.ravel() for a in values.values()]))))
        print("Reopened", method, flush=True)
    save(dest/"frozen.csv", rows)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
