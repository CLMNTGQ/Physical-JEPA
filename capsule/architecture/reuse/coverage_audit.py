"""Retrospective fixed-packet audit. No sensor data, optimizer or simulator."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from capacity import ACTIONS, B, S, SIGNS, dictionary, grid, load, packet_signs
from basis import monomials
from crossing import crossing, group_weight
from design import Z

HERE = Path(__file__).parent
PARITY = Z.prod(1)
PREFIX = Z[:, :4].prod(1)
FULL = PARITY[:, None] == PARITY[None, :]
DEGREES = np.array([0] + [len(m) for m in monomials(5, 5)])


def characters(keys):
    return np.column_stack([np.ones(len(Z))]+[Z[:, k].prod(1) for k in keys])


def readers(group):
    raw, q, cube, any_role = [characters(monomials(5, p)) for p in (1, 2, 3, 5)]
    expanded = characters(dictionary(6, S))
    return {name: crossing(x, y, group, group) for name, x, y in (
        ("linear", raw, raw), ("quadratic", q, q), ("compiled", q, expanded),
        ("cubic", cube, cube), ("free_support", q, any_role), ("free_body", any_role, q))}


def total_four(values):
    """All joint degrees through four. No pair of complementary products fits."""
    h = characters(monomials(5, 5))
    t = np.zeros(FULL.shape)
    t[FULL] = values
    w = h.T @ t @ h / FULL.sum()
    w[np.add.outer(DEGREES, DEGREES) > 4] = 0.
    return h @ w @ h.T


def fit(observed, models):
    estimates = {k: v.complete(observed) for k, v in models.items()}
    estimates["total_four"] = total_four(observed)
    return estimates


def fibers(rule):
    signed = packet_signs(SIGNS, rule)
    locs = np.array([np.flatnonzero((signed == z).all(1)) for z in Z])
    np.testing.assert_array_equal(np.sort(locs.ravel()), np.arange(64))
    if locs.shape != (32, 2):
        raise AssertionError("invalid packet multiplicity")
    return locs


def blocks(table, rows, cols):
    """Two completions on each role, adjacent within each packet."""
    return table[np.ix_(rows.ravel(), cols.ravel())].reshape(32, 2, 32, 2)


def errors(t):
    """Pooled squared errors on the two held rectangles only."""
    a = []
    for sign in (-1, 1):
        block = t[np.repeat(PARITY == sign, 2)][:, np.repeat(PARITY != sign, 2)]
        centered = block-block.mean(1, keepdims=True)
        a.append([np.mean(block**2), 2*np.mean(centered**2),
                  4*np.mean((centered-centered.mean(0))**2)])
    return np.mean(a, axis=0)


def scores(raw, packet, pred):
    repeat = lambda v: np.repeat(np.repeat(v, 2, axis=0), 2, axis=1)
    truth = raw.reshape(64, 64)
    loss = errors(truth-repeat(pred))
    gap = errors(repeat(packet-pred))
    irreducible = errors(truth-repeat(packet))
    np.testing.assert_allclose(loss, irreducible+gap, atol=1e-10, rtol=1e-10)
    return dict(observed_mean=float(np.sqrt(np.mean((packet-pred)[FULL]**2))),
                **{name: float(np.sqrt(v)) for name, v in zip(
                    ("held_scalar", "held_signed", "held_double", "reader_scalar",
                     "reader_signed", "reader_double"), np.r_[loss, gap], strict=True)})


def run():
    prefix, models = readers(PREFIX), readers(PARITY)
    diagnostics = {name: {arm: model.audit() for arm, model in bank.items()}
                   for name, bank in (("prefix", prefix), ("full", models))}
    bodies, supports = fibers(B), fibers(S)
    records, checks = [], []
    for (r, k), outputs in grid(load())[0].items():
        raw = blocks(outputs["scalar"][:, :, 0], bodies, supports)
        packet = raw.mean((1, 3))
        pred = fit(packet[FULL].copy(), models)
        mean = (pred["free_support"]+pred["free_body"])/2
        checks.append(float(np.max(np.abs(mean-pred["quadratic"])[~FULL])))
        # Oracle receives held outcomes only to quantify irreducible packet error.
        pred["oracle"] = packet
        records.append(dict(radius=r, speed=float(ACTIONS[k]), scores={
            name: scores(raw, packet, estimate) for name, estimate in pred.items()}))
    pooled = {name: {metric: float(np.sqrt(np.mean([
        row["scores"][name][metric]**2 for row in records]))) for metric in data}
        for name, data in records[0]["scores"].items()}
    return dict(protocol_sha256=sha256((HERE/"COVERAGE.md").read_bytes()).hexdigest(),
                pairs_per_setting=int(FULL.sum()), observed_completions_per_pair=4,
                group_count_16_one_switch=group_weight(range(16), [(0, 15)]),
                geometry=diagnostics, total_four_terms=int((np.add.outer(DEGREES, DEGREES) <= 4).sum()),
                max_average_identity_error=max(checks), pooled=pooled, cells=records)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
