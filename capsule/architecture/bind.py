"""Materialize the shared six-bit diagnostic as one PyTorch opening.

The six bits index sign choices in a grid of the *old* 32-bit pilot codes.
This has no sensor writer. The algebraic solution uses the calibration block
only. A single kernel network interpolates three commands without SGD.
"""
from itertools import combinations, product

import numpy as np
import torch

from audit import ACTIONS, HERE, expand, frozen_grid
from model import Opening, pack, unpack
from transfer import centered, compress, splits


@torch.no_grad()
def bind(train_latents, bits, masks):
    pairs = tuple(combinations(range(6), 2))
    dictionary = expand(bits, pairs)
    basis = compress(np.concatenate(train_latents, -1), dictionary, masks)
    op = Opening(6, train_latents[0].shape[-1], pairs, rank=6).double()
    for role, f in zip(("body", "support"), basis):
        matrix = np.linalg.lstsq(dictionary, f, rcond=None)[0]
        op.maps[role].weight.copy_(torch.tensor(matrix.T))
    a, b = [np.linalg.pinv(np.column_stack([np.ones(m.sum()), f[m]]))
            for f, m in zip(basis, masks)]
    kernels = np.stack([np.einsum("in,nmd,jm->ijd", a, z, b, optimize=True).ravel()
                        for z in train_latents])
    # Two distinct thresholds and a constant suffice on three distinct speeds.
    first, _, last = op.kernel
    first.weight.zero_()
    first.bias.zero_()
    first.weight[:2].fill_(10.)
    first.bias[:2].copy_(-10 * torch.tensor((ACTIONS[1:] + ACTIONS[:-1])/2))
    hidden = torch.tanh(first(torch.tensor(ACTIONS[:, None])))[:, :2]
    design = torch.cat((hidden, torch.ones((3, 1), dtype=torch.double)), dim=1)
    weights = torch.linalg.solve(design, torch.tensor(kernels))
    last.weight.zero_()
    last.weight[:, :2].copy_(weights[:2].T)
    last.bias.copy_(weights[2])
    return op.eval()


@torch.no_grad()
def demo():
    bits = np.array(list(product((-1., 1.), repeat=6)))
    _, _, (b, s) = next(splits(bits))
    with np.load(HERE.parent / "shared.npz", allow_pickle=False) as archive:
        params = dict(archive)
    grids = [frozen_grid(params, bits, 1., i)[0] for i in range(len(ACTIONS))]
    op = bind([z[b][:, s] for z in grids], bits, (b, s))
    body, support = (pack(torch.tensor(bits[~mask])) for mask in (b, s))
    results = []
    for q, grid in zip(ACTIONS, grids):
        y = op(unpack(body, 6).double().repeat_interleave(32, 0),
               unpack(support, 6).double().repeat(32, 1),
               torch.full((32*32, 1), float(q), dtype=torch.double))
        actual = centered(grid[~b][:, ~s])
        error = centered(y.numpy().reshape(32, 32, -1)) - actual
        results.append(float(np.sum(error**2) / np.sum(actual**2)))
    return results


if __name__ == "__main__":
    for speed, error in zip(ACTIONS, demo()):
        print(f"{speed:.2f} m/s   relative squared interaction error {100*error:.4f}%")
