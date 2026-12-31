"""Calibrate and seal fixed five-bit messages without evaluating held pairs."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "adaptive"))
from evaluate import ACTIONS, RADII, SIGNS, layer, load, messages, silu
from stress import CANDIDATES, ids, rectangles
from writers import center_supports, independent, optimize

CAL = ((.5, 0), (.5, 1), (2., 0), (2., 1))
LAST = 65535
PARITY = 65536
CONSTANTS = [0, LAST]
ONE = sorted(CANDIDATES)
# Columns are the constant, sign 5, sign 6 and product on each suffix.
H = np.array([[1., -1, -1, 1], [1., -1, 1, -1],
              [1., 1, -1, -1], [1., 1, 1, 1]])


def choice(rule):
    if not isinstance(rule, (int, np.integer)) or not 0 <= rule <= PARITY:
        raise ValueError("invalid policy")
    return (np.full(16, 2) if rule == PARITY else
            (int(rule) >> np.arange(16)) & 1)


def write(signs, rule):
    """No other object or query is available at writing time."""
    x = np.asarray(signs)
    if x.shape != (6,) or not np.isin(x, [-1, 1]).all():
        raise ValueError("one six-sign input expected")
    h = int((x[:4] > 0) @ np.array([8, 4, 2, 1]))
    a = int(choice(rule)[h])
    bit = (x[4+a] > 0) if a < 2 else ((x[4] > 0) != (x[5] > 0))
    return bytes([2*h + int(bit)])


def decode(packet, rule):
    """Return both completions using only the public policy and the byte."""
    if not isinstance(packet, bytes) or len(packet) != 1 or packet[0] > 31:
        raise ValueError("invalid packet")
    h, bit = divmod(packet[0], 2)
    a = int(choice(rule)[h])
    if a == 2:
        return (4*h+bit, 4*h+3-bit)
    lo = 4*h + (bit << (1-a))
    return lo, lo + (1 << a)


def codes(rule):
    return b"".join(write(x, rule) for x in SIGNS)


def mates(rule):
    return np.arange(64) ^ (choice(rule)[np.arange(64)//4]+1)


def values(params, x, y, k):
    """Return uncompressed forecasts everywhere on an allowed rectangle."""
    n, m = len(x), len(y)
    q = np.full((n*m, 1), params["speeds"][k])
    u = np.concatenate((np.repeat(x, m, axis=0), np.tile(y, (n, 1)), q), 1)
    h = silu(layer(u.astype(np.float32), params, "predictor.0"))
    h = silu(layer(h, params, "predictor.2"))
    z = layer(h, params, "predictor.4").astype(float).reshape(n, m, -1)
    f = z @ params["reader"] + params["intercept"]
    return dict(scalar=f[:, :, 9:10], trajectory=f, embedding=z)


def training(lookup, orientation):
    """Request only the four permitted settings and two allowed rectangles."""
    out = []
    for a, b in rectangles(orientation):
        inputs = [lookup(r, k, ids(a), ids(b)) for r, k in CAL]
        out.append((a, b, {key: np.concatenate([item[key] for item in inputs], 2)
                           for key in inputs[0]}))
    return out


def energy(f):
    """Squared suffix coefficients averaged over channels, one block per prefix pair."""
    n, m, d = f.shape
    if n % 4 or m % 4 or not np.isfinite(f).all():
        raise ValueError("expected complete four-element suffix groups")
    blocks = center_supports(f).reshape(n//4, 4, m//4, 4, d)
    z = np.einsum("iajbd,au,bv->ijuvd", blocks, H, H, optimize=True) / 16.
    return np.mean(z*z, axis=-1)


def bank(train, target="scalar"):
    e = np.zeros((16, 16, 4, 4))
    for a, b, f in train:
        e[np.ix_(a, b)] = energy(f[target])
    return e


def losses(e):
    """Discarded energy for every pair of suffix choices, and each unary cost."""
    # Sum discarded energies directly. Subtracting two large norms is unnecessary.
    both = np.empty((*e.shape[:2], 3, 3))
    left, right = np.empty((len(e), 3)), np.empty((e.shape[1], 3))
    for a in range(3):
        drop = [h for h in (1, 2, 3) if h != a+1]
        left[:, a] = e[:, :, drop, :].sum((1, 2, 3))
        right[:, a] = e[:, :, :, drop].sum((0, 2, 3))
        for b in range(3):
            keep = np.zeros((4, 4), dtype=bool)
            keep[np.ix_([0, a+1], [0, b+1])] = True
            both[:, :, a, b] = e[:, :, ~keep].sum(2)
    return both, left, right


def restricted(blocks, rules):
    rules = sorted(rules)
    a = np.array([choice(x) for x in rules])
    i, j = np.indices((16, 16))
    total = blocks[i, j, a[:, None, :, None], a[None, :, None, :]].sum((-2, -1))
    u, v = np.unravel_index(total.argmin(), total.shape)
    return rules[u], rules[v]


def fit(train, diagnostics=True):
    c, b, s = losses(bank(train))
    fixed = restricted(c, CONSTANTS)
    sep = independent(b[:, :2], s[:, :2])
    policies = dict(fixed=fixed, with_parity=restricted(c, [0, LAST, PARITY]),
                    one=restricted(c, ONE), independent=sep,
                    body_only=(sep[0], fixed[1]), support_only=(fixed[0], sep[1]))
    if diagnostics:
        for key in train[0][2]:
            blocks = c if key == "scalar" else losses(bank(train, key))[0]
            policies["joint_"+key] = optimize(blocks[:, :, :2, :2])[0]
    return policies


def storage(name, pair):
    if name == "one":
        return bytes([16*ONE.index(pair[0])+ONE.index(pair[1])])
    if name in ("fixed", "with_parity"):
        options = [0, LAST, PARITY]
        return bytes([3*options.index(pair[0])+options.index(pair[1])])
    return b"".join(int(policy).to_bytes(2, "little") for policy in pair)


def serialize(policies):
    return {name: dict(rules=list(map(int, pair)), packed=storage(name, pair).hex(),
                       body=codes(pair[0]).hex(), support=codes(pair[1]).hex())
            for name, pair in policies.items()}


def select(params, inputs, orientation, diagnostics=True):
    def lookup(r, k, i, j):
        b, s = inputs[r]
        return values(params, b[i], s[j], k)
    train = training(lookup, orientation)
    return dict(train_xor=orientation,
                settings=[[r, float(ACTIONS[k])] for r, k in CAL],
                rectangles=[dict(rows=ids(a).tolist(), cols=ids(b).tolist())
                            for a, b, _ in train],
                policies=serialize(fit(train, diagnostics)))


def seal():
    params = load()
    inputs = {r: messages(params, r)[1] for r in RADII}
    return dict(pilot_sha256=sha256((HERE.parents[1]/"shared.npz").read_bytes()).hexdigest(),
                protocol_sha256=sha256((HERE/"PROTOCOL.md").read_bytes()).hexdigest(),
                primary=select(params, inputs, 0), reverse=select(params, inputs, 1))


if __name__ == "__main__":
    print(json.dumps(seal(), indent=2, allow_nan=False))
