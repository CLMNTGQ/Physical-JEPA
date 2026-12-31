"""Seal the evidence, reader predictions and decisions before requesting scored outcomes."""
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from certificate import anchor_region, declare, gain, validation_pass
from design import (CHECKS, COMMANDS, KNOTS, OBS, contrasts, fit, loadings,
                    panel, predict)
from systems import LAWS, SEEDS, make_world

HERE = Path(__file__).parent
PLAN = ("none", "three", "six", "nine", "repeat")
METRICS = {"signed": False, "double": True}


def rows(d, plan):
    if plan == "repeat":
        return d["repeated"]
    return d["anchors"][:{"none":0, "three":3, "six":6, "nine":9}[plan]]


def historical(read):
    """This stage has access to fitting pairs only."""
    measurements = read(OBS, KNOTS)
    return fit(measurements)


def collect(read, d, plan):
    """Public acquisition policy. A panel cannot read anchors outside its budget."""
    p = rows(d, plan)
    return read(p, [0.])[0], read(d["validation"], CHECKS)


@dataclass
class Forecast:
    region: object
    accepted: bool
    base: np.ndarray
    predicted: dict
    intervals: dict
    gains: dict
    signed_choices: dict

    def digest(self):
        h = sha256()
        for x in [self.region.center, self.region.null, self.region.radius, self.accepted,
                  self.base, *self.predicted.values(), *self.intervals.values(),
                  *self.gains.values(), *self.signed_choices.values()]:
            h.update(np.asarray(x, dtype="<f8").tobytes())
        return h.hexdigest()


def prepare(readers, d, plan, anchors, validation):
    """No response accessor, seed or world label is available here."""
    p, score = rows(d, plan), d["score"]
    baseline = {"full": readers["full"]}
    nominal = predict(baseline, p, [0.])["full"][0]
    region = anchor_region(p, nominal, anchors)
    validate = d["validation"]
    accepted = validation_pass(region, predict(baseline, validate, CHECKS)["full"],
                               loadings(validate, CHECKS), validation)
    raw = predict(readers, score, COMMANDS)
    base = raw["full"]
    sensitivity = loadings(score, COMMANDS)
    correction = sensitivity @ region.center
    corrected = {k+"_updated": a+correction for k, a in raw.items()}
    predictions = {**raw, **corrected}
    intervals, gains, choices = {}, {}, {}
    for key, double in METRICS.items():
        f = contrasts(base, double)
        h = contrasts(sensitivity, double)
        intervals[key] = region.interval(f, h)
        gains[key] = gain(region, contrasts(raw["quadratic"], double),
                          contrasts(raw["selected"], double), f, h)
        choices[key] = declare(*intervals[key]) if accepted else np.zeros(len(f), int)
    return Forecast(region, accepted, base, predictions, intervals, gains, choices)


def run():
    d = panel()
    archive = dict(protocol=sha256((HERE/"PROTOCOL.md").read_bytes()).hexdigest(),
                   design={k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in d.items()},
                   seeds=list(SEEDS), records=[])
    for seed in SEEDS:
        # Keep exactly one common fitting table. Independent summation of the two
        # completions may differ by roundoff in the mathematically identical worlds.
        ref = make_world(seed, "local").read(OBS, KNOTS)
        readers = fit(ref)
        for law in LAWS:
            read = make_world(seed, law).read
            np.testing.assert_allclose(read(OBS, KNOTS), ref, atol=1e-12, rtol=0.)
            for plan in PLAN:
                forecast = prepare(readers, d, plan, *collect(read, d, plan))
                archive["records"].append(dict(
                    seed=seed, law=law, plan=plan, rank=forecast.region.rank,
                    accepted=forecast.accepted, payload=forecast.digest(),
                    gain={k: [float(c), float(w)] for k, (c, w) in forecast.gains.items()}))
    return archive


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
