"""Reproduce the architecture checks without a trajectory or a training run."""
import json
from itertools import combinations, product
from pathlib import Path
import sys

import numpy as np

from graph import anchor_weights, counts, split_error

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[1] / "mode_test"))
from demo import codec, layer, silu
from experiment import ACTIONS, SOURCE, TRAIN_SEED, draw


def expand(bits, pairs):
    return np.column_stack([bits] + [bits[:, i] * bits[:, j] for i, j in pairs])


def layout():
    # draw() constructs the input manifest. No trajectories or held-out draws.
    m, k, tau, _ = draw(TRAIN_SEED, True)
    n = len(m)
    assert len(set(m)) == n and len(set(k.ravel())) == 2 * n
    assert len(set(zip(k.ravel(), tau.ravel()))) == 2 * n
    assert not set(ACTIONS) & set(SOURCE)
    original = [(i, 2 * i + j) for i in range(n) for j in (0, 1)]
    # Within each (law, mass range, stiffness range), retain all bodies.
    # A pair uses the two supports of its first member. Leave odd rows alone.
    assert np.array_equal(k[:, 0] > 200., k[:, 1] > 200.)
    strata = np.column_stack((np.arange(n) % 3, m > 1., k[:, 0] > 200.))
    planned = []
    sizes = []
    for group in np.unique(strata, axis=0):
        rows = np.flatnonzero((strata == group).all(1))
        sizes.append(len(rows))
        for start in range(0, len(rows), 2):
            for i in rows[start:start+2]:
                planned.extend((int(i), 2 * int(rows[start]) + j) for j in (0, 1))
    return dict(seed=TRAIN_SEED, commands=ACTIONS.tolist(), sizes=sizes,
                original=counts(original), proposed=counts(planned))


def exact_case():
    bits = np.array(list(product((-1, 1), repeat=2)))
    lifted = expand(bits, [(0, 1)])
    target = 4 * np.eye(4) - 1
    return {name: split_error(target, bits, bits, phi, phi, phi @ phi.T)
            for name, phi in [("raw", bits), ("one_product", lifted)]}


def anchors():
    """Ideal raw-bit designs. No claim that a physical writer can attain them."""
    h = np.ones((1, 1))
    for _ in range(4):
        h = np.block([[h, h], [h, -h]])
    single = np.vstack([np.ones(16), 1 - 2*np.eye(16)])
    balanced = np.vstack([h, -h])
    results = {}
    for key, features in [("single_flip", single), ("balanced", balanced)]:
        centered = features - features.mean(0)
        weights = anchor_weights(features, 2*np.ones(16))
        results[key] = dict(objects_per_side=len(features), edges=len(features)**2,
                            mixed_rank=int(np.linalg.matrix_rank(centered))**2,
                            gain=float(np.linalg.norm(np.outer(weights, weights))))
    return results


def codebook(params, role, bits, radius):
    c = codec(params, role)
    messages = c.seal(c.mean + (bits * radius * c.sd) @ c.axes)
    assert len(np.unique(messages, axis=0)) == len(bits)
    return c.open(messages)


def frozen_grid(params, bits, radius, index):
    # Old 32-bit pilot codes, all 64 signs of the six pre-quantization axes.
    # These probes in code space need not be attainable by physical histories.
    b = codebook(params, "body", bits, radius)
    s = codebook(params, "support", bits, radius)
    n = len(bits)
    a = np.full((n*n, 1), params["speeds"][index])
    x = np.concatenate((np.repeat(b, n, axis=0), np.tile(s, (n, 1)), a), 1).astype("float32")
    h = silu(layer(x, params, "predictor.0"))
    h = silu(layer(h, params, "predictor.2"))
    z = layer(h, params, "predictor.4").astype(float).reshape(n, n, -1)
    x200 = (z @ params["reader"][:, 9] + params["intercept"][9])[..., None]
    return z, x200


def basis_from_other_commands(other, signs, rank, unrestricted=False):
    """Truncated HOSVD of other latent grids. Axes are shared across commands."""
    if unrestricted:
        dictionary = np.eye(len(signs))
    else:
        dictionary = expand(signs, combinations(range(signs.shape[1]), 2)) / np.sqrt(len(signs))
    bank = np.concatenate(other, axis=-1)
    bank = bank - bank.mean(0) - bank.mean(1, keepdims=True) + bank.mean((0, 1))
    coef = np.einsum("ni,nmd,mj->ijd", dictionary, bank, dictionary, optimize=True)

    def left_vectors(tensor):
        matrix = tensor.reshape(len(tensor), -1)
        _, vectors = np.linalg.eigh(matrix @ matrix.T)
        return dictionary @ vectors[:, -rank:]
    return left_vectors(coef), left_vectors(coef.swapaxes(0, 1))


def energy(table, bits, subspaces):
    """Fraction of mixed energy *lost* after uniform orthogonal projection."""
    mixed = table - table.mean(0) - table.mean(1, keepdims=True) + table.mean((0, 1))
    total = np.sum(mixed**2)
    if total < 1e-20:
        raise ValueError("no mixed signal")
    result = {"rms_double_swap": float(2 * np.sqrt(total / np.prod(table.shape[:2])))}
    for key, pairs in (("raw", []), ("first_pair", [(0, 1)]),
                       ("all_pairs", list(combinations(range(bits.shape[1]), 2)))):
        phi = expand(bits, pairs)
        assert np.array_equal(phi.T @ phi, len(phi) * np.eye(phi.shape[1]))
        coeff = np.einsum("ni,nmd,mj->ijd", phi, mixed, phi, optimize=True) / len(phi)
        result[key] = float(1 - np.sum(coeff**2) / total)
    for key, (u, v) in subspaces.items():
        # Project the scored table itself. This measures capacity, not prediction.
        coef = np.einsum("ni,nmd,mj->ijd", u, mixed, v, optimize=True)
        result[key] = float(1 - np.sum(coef**2) / total)
    if table.shape[-1] == 1:
        singular = np.linalg.svd(mixed[..., 0], compute_uv=False)
        for k in (6, 7, 21):
            result["best_rank_" + str(k)] = float(np.sum(singular[k:]**2) / total)
    return result


def frozen():
    signs = np.array(list(product((-1, 1), repeat=6)), dtype=float)
    results = []
    with np.load(HERE.parent / "shared.npz", allow_pickle=False) as archive:
        params = dict(archive)
    for radius in (.5, 1., 2.):
        grids = [frozen_grid(params, signs, radius, i) for i in range(len(ACTIONS))]
        for i, speed in enumerate(ACTIONS):
            latent, x200 = grids[i]
            other = [z for j, (z, _) in enumerate(grids) if i != j]
            subspaces = {key: basis_from_other_commands(other, signs, 6, unrestricted)
                         for key, unrestricted in (("quadratic_6", False),
                                                   ("unrestricted_6", True))}
            results.append(dict(radius=radius, speed=float(speed),
                                latent=energy(latent, signs, subspaces),
                                x200=energy(x200, signs, subspaces)))
    return results


def rounded(obj):
    if isinstance(obj, dict):
        return {k: rounded(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [rounded(v) for v in obj]
    if isinstance(obj, float):
        return round(obj, 8)
    return obj


if __name__ == "__main__":
    print(json.dumps(rounded(dict(layout=layout(), exact=exact_case(), anchors=anchors(), frozen=frozen())),
                     indent=2, allow_nan=False))
