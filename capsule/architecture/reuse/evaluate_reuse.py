"""Score immutable messages on every held pair and all three later commands."""
from hashlib import sha256
import json

import numpy as np

from packets import (ACTIONS, HERE, RADII, decode, ids, load, messages,
                     rectangles, seal, storage, values)
from evaluate import metrics, read_network

READERS = ("completion", "single")
CONTROLS = ("fixed", "with_parity")


def unpack(name, item, role, indices):
    """Select the two compatible indices from the byte. No hidden sign is read."""
    pair = item["rules"]
    if storage(name, pair).hex() != item["packed"]:
        raise ValueError("rule identifier mismatch")
    raw = bytes.fromhex(item[role])
    if len(raw) != 64:
        raise ValueError("invalid codebook")
    stream = np.frombuffer(raw, dtype=np.uint8)[indices]
    packets, which, counts = np.unique(stream, return_inverse=True, return_counts=True)
    locs = np.array([decode(bytes([c]), pair[int(role == "support")]) for c in packets])
    if not (np.all(counts == 2) and np.array_equal(np.sort(locs.ravel()), indices)
            and np.all((locs[which] == indices[:, None]).any(axis=1))):
        raise ValueError("completion outside the scored block or wrong packet")
    return locs, which


def read_block(params, x, y, k, row, col):
    """Run the same frozen network on the compatible inputs for each packet."""
    (a, u), (b, v) = row, col
    complete = read_network(params, x[a.ravel()], y[b.ravel()], k)
    pred = complete.reshape(len(a), 2, len(b), 2, -1).mean((1, 3))
    one = read_network(params, x[a].mean(1), y[b].mean(1), k)
    return dict(completion=pred[np.ix_(u, v)], single=one[np.ix_(u, v)])


def pool(items):
    return {k: float(max(item[k] for item in items) if k == "maximum" else
                     np.sqrt(np.mean([item[k]**2 for item in items]))) for k in items[0]}


def summarize(rows):
    results = {}
    for reader in READERS:
        scores = {name: pool([r[reader][name] for r in rows]) for name in rows[0][reader]}
        comparisons = {}
        for name in ("independent", "one"):
            checks = {}
            for ref in CONTROLS + (("one",) if name == "independent" else ()):
                base = scores[ref]["signed"]
                gain = 1 - scores[name]["signed"]/base if base > 0 else None
                wins = sum(r[reader][name]["signed"] < r[reader][ref]["signed"]-1e-10
                           for r in rows)
                checks[ref] = dict(gain=gain, wins=wins,
                                   passed=gain is not None and gain >= .05 and wins >= 7)
            comparisons[name] = dict(against=checks, passed=all(d["passed"] for d in checks.values()),
                                     double_ok=all(scores[name]["double_change"] <= scores[r]["double_change"]
                                                   for r in CONTROLS))
        selected = next((name for name in ("independent", "one") if comparisons[name]["passed"]), None)
        results[reader] = dict(scores=scores, tests=comparisons, selected=selected)
    decision = results["completion"]["selected"]
    if results["single"]["selected"] != decision:
        decision = None
    supports = decision is not None and all(results[r]["tests"][decision]["double_ok"] for r in READERS)
    return dict(readers=results, selected=decision, double_ok=supports)


def score(params, inputs, record, signed_only=False):
    policies = record["policies"]
    held = rectangles(1-record["train_xor"])
    rows = []
    for r in RADII:
        x, y = inputs[r]
        for k, speed in enumerate(ACTIONS):
            accum = {c: {name: [] for name in policies} for c in READERS}
            for a, b in held:
                i, j = ids(a), ids(b)
                for rect in record["rectangles"]:
                    if np.intersect1d(i, rect["rows"]).size and np.intersect1d(j, rect["cols"]).size:
                        raise ValueError("training and scoring overlap")
                f = values(params, x[i], y[j], k)["trajectory"]
                cache = {}
                for name, item in policies.items():
                    row = unpack(name, item, "body", i)
                    col = unpack(name, item, "support", j)
                    key = (item["body"], item["support"])
                    if key not in cache:
                        estimates = read_block(params, x, y, k, row, col)
                        cache[key] = {c: metrics(f, p) for c, p in estimates.items()}
                        if signed_only:
                            for result in cache[key].values():
                                del result["trajectory"]
                    for c in READERS:
                        accum[c][name].append(cache[key][c])
            rows.append(dict(radius=r, speed=float(speed),
                             **{c: {name: pool(v) for name, v in data.items()}
                                for c, data in accum.items()}))
    return dict(summary=summarize(rows), rows=rows)


def run():
    data = (HERE / "sealed.json").read_bytes()
    sealed = json.loads(data)
    if sealed != seal():
        raise ValueError("calibration or policy bytes changed")
    params = load()
    inputs = {r: messages(params, r)[1] for r in RADII}
    return dict(sealed_sha256=sha256(data).hexdigest(),
                primary=score(params, inputs, sealed["primary"]),
                reverse=score(params, inputs, sealed["reverse"]))


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
