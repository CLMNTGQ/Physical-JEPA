"""Exact signed gain identity and alternative splits. Reuse verified models."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from budget import (D, FEATURES, H, HERE, J, SETTINGS, Z, calibrate, decode, encode,
                    pack_tables, values)
from coverage_audit import PARITY
from crossfit import read_fit


def alternatives():
    """Use either orientation for each weight-nine split plus the original reverse."""
    yield "full_reverse", PARITY, -PARITY
    for j in range(10):
        b = PARITY*Z[:, j] if j < 5 else PARITY
        s = PARITY*Z[:, j-5] if j >= 5 else PARITY
        for sign in (1, -1):
            yield f"omit_{j+1}_{'same' if sign == 1 else 'opposite'}", b, sign*s


def loss(residual, b, s):
    losses = []
    for sign in (-1, 1):
        block = residual[:, np.repeat(b == sign, 2)][:, :, np.repeat(s != sign, 2)]
        if block.shape != (9, 32, 32):
            raise ValueError("unbalanced packet split")
        x = block-block.mean(2, keepdims=True)
        losses.append([2*np.mean(x*x), 4*np.mean((x-x.mean(1, keepdims=True))**2)])
    return np.mean(losses, axis=0)


def solve(observed, same):
    c, masks = calibrate(observed, design=same)
    out = {}
    for name in ("quadratic", "select_99"):
        u, m = decode(encode(c, masks[name], name), name)
        out[name] = np.zeros_like(c)
        out[name][:, m] = u
    return c, out


def geometry(packet, c, params, losses, b, s):
    """Fixed observations. The omitted coefficients enter only after scoring."""
    u, v = params["select_99"], params["quadratic"]
    # Within either support group both the constant and its parity are constant.
    active = (D > 0) & (np.abs(s @ H[:, J]) < len(s))
    delta = (u-v)*active
    # c is the folded, unrounded coefficient measured on the observed half.
    fit_gain = 2*np.sum(delta*(2*c-u-v))/9
    complement = np.outer(b, s)
    hidden = (packet*complement).reshape(9, -1) @ FEATURES.reshape(1024, -1)/1024
    correction = 8*np.sum(delta*hidden)/9
    actual = losses["quadratic"][0]-losses["select_99"][0]
    np.testing.assert_allclose(fit_gain-correction, actual, rtol=1e-10, atol=1e-11)
    slope = 8*np.linalg.norm(delta)/3
    return dict(observed_gain=float(fit_gain), correction=float(correction),
                held_gain=float(actual), slope=float(slope),
                radius=float(fit_gain/slope) if slope > 0 and fit_gain > 0 else None,
                actual_norm=float(np.linalg.norm(hidden*(delta != 0))/3))


def compare(raw, b, s):
    same = b[:, None] == s[None, :]
    packet = raw.mean((2, 4))
    c, params = solve(packet[:, same], same)
    losses = {}
    for k, w in params.items():
        prediction = (w @ FEATURES.reshape(1024, -1).T).reshape(9, 32, 32)
        r = raw.reshape(9, 64, 64)-np.repeat(np.repeat(prediction, 2, 1), 2, 2)
        losses[k] = loss(r, b, s)
    scores = {k: np.sqrt(x).tolist() for k, x in losses.items()}
    scores["gain_analysis"] = geometry(packet, c, params, losses, b, s)
    return scores


def summarize(rows):
    measures = {}
    for i, metric in enumerate(("signed", "double_change")):
        x = np.array([s["quadratic"][i] for s in rows])
        y = np.array([s["select_99"][i] for s in rows])
        measures[metric] = dict(pooled_reduction=float(1-np.linalg.norm(y)/np.linalg.norm(x)),
                                by_seed=(1-y/x).tolist(), wins=int((y < x).sum()))
    a, d = measures.values()
    measures["passed"] = a["pooled_reduction"] >= .05 and a["wins"] >= 4 and d["pooled_reduction"] >= 0
    return measures


def run(cache):
    registry = (cache/"registry.json").read_bytes()
    if registry != (HERE/"registry.json").read_bytes():
        raise ValueError("unverified cache")
    pilot = json.loads((HERE/"budget.json").read_text())
    records = [r for r in json.loads(registry)["fits"]
               if r["name"] == "interventions" and r["seed"] != 1801]
    result = []
    for item in records:
        p, inputs, _ = read_fit(cache, item)
        tables = {(r, k): values(p, *inputs[r], k) for r, k in SETTINGS}
        raw = pack_tables(tables)
        reference = next(f for f in pilot["fits"] if f["seed"] == item["seed"] and
                         f["model"] == item["name"])["results"]
        primary = compare(raw, PARITY, PARITY)
        for arm in ("quadratic", "select_99"):
            target = [reference[arm][key] for key in ("held_signed", "held_double")]
            np.testing.assert_allclose(primary[arm], target, rtol=1e-10)
        result.append(dict(seed=item["seed"], primary=primary,
                           alternatives={k: compare(raw, b, s) for k, b, s in alternatives()}))
    pooled = {k: summarize([item["alternatives"][k] for item in result])
              for k, _, _ in alternatives()}
    ranges = {}
    for metric in ("signed", "double_change"):
        x = [r[metric]["pooled_reduction"] for r in pooled.values()]
        ranges[metric] = [min(x), float(np.median(x)), max(x)]
    return dict(protocol_sha256=sha256((HERE/"ROBUSTNESS.md").read_bytes()).hexdigest(),
                passed=sum(v["passed"] for v in pooled.values()), ranges=ranges, summary=pooled,
                fits=result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path)
    print(json.dumps(run(cli.parse_args().cache), indent=2, allow_nan=False))
