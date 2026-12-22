"""Development checks of source information and the frozen model's dependence on it."""

import argparse
from pathlib import Path

import numpy as np
import torch

from common import FAMILIES, FIT, ROOT, bank, save
from infer import Forecast


def inputs():
    blocks = []
    for first in FAMILIES[FIT::8]:
        with np.load(ROOT / f"bank/inputs-{first}.npz") as f:
            np.testing.assert_array_equal(f["family"], np.arange(first, first + 8))
            blocks.append(f["history"])
    h = np.concatenate(blocks)
    assert h.shape == (32, 3, 12, 3, 3, 2, 8, 20) and np.isfinite(h).all()
    # Only the first edge carries query payload variation, only the last varies by tile.
    assert (h[:, :, :, :, :2] == h[:, :, :1, :, :2]).all()
    assert (h[:, :, :, :, 1:] == h[:, :1, :, :, 1:]).all()
    return h


def classify(train, test):
    """Fit on other families. Each prediction uses only its own raw source features."""
    scale = train.std((0, 1))
    scale[scale == 0] = 1
    # Compare squared distances by their difference, cancelling the common term.
    base = train[:, 0].mean(0)
    alt = train[:, 1:].mean((0, 1))
    if (train == train[:, :1]).all():
        # Repeated values summed in different orders can otherwise create roundoff.
        alt = base
    return np.sum(((test - (base + alt) / 2) / scale) * ((alt - base) / scale), -1) > 0


def source_rows(h):
    for k, cmd in enumerate((5, 2)):
        for t in range(1, 9):
            # The last edge is duplicated exactly across three payload columns.
            x = h[:, 0, :, :, 2, k, :t].reshape(32, 12, -1).astype(float)
            distinct = np.any(x[:, 1:] != x[:, :1], -1)
            pred = np.zeros(x.shape[:2], dtype=bool)
            for test, fit in [(slice(0, 16), slice(16, 32)), (slice(16, 32), slice(0, 16))]:
                pred[test] = classify(x[fit], x[test])
            assert (pred[:, 1:][~distinct] == np.broadcast_to(pred[:, :1], distinct.shape)[~distinct]).all()
            specificity, sensitivity = (~pred[:, 0]).mean(), pred[:, 1:].mean()
            yield dict(source=cmd, time_s=t / 5, distinct=distinct.sum(), comparisons=distinct.size,
                       recall_base=specificity, recall_alt=sensitivity,
                       balanced_accuracy=(specificity + sensitivity) / 2)


def masks(h):
    xy = bank(ROOT / "bank")["xy"][FIT:].astype(float) * 1000
    effect = xy[:, :, :, :1, :, 0] - xy[..., 0]
    with np.load(ROOT / "results/paired_jepa.npz") as f:
        archived = f["paired_jepa"]
    for i, seed in enumerate(range(62181, 62186)):
        fn = Forecast(ROOT / "weights" / f"paired-{seed}.npz")
        for mask in ("none", 5, 2):
            x = h.copy()
            if mask != "none":
                x[:, :, :, :, 2, (5, 2).index(mask)] = fn.mean
            # Keep the original inference batch shape and never pass a sibling.
            pred = np.stack([
                fn(x[:, :, k].reshape(-1, 3, 3, 2, 8, 20)).reshape(32, 3, 8, 2)
                for k in range(12)
            ], axis=2)
            if mask == "none":
                np.testing.assert_allclose(pred, archived[i], atol=1e-4, rtol=0)
            change = pred[:, :, :1, :, 0] - pred[..., 0]
            if mask == 2:
                np.testing.assert_array_equal(change, np.zeros_like(change))
            # Match the sweep's two-world convention, counting A in every pair.
            sq = (pred[:, :, None] - xy) ** 2
            yield dict(fit=seed, masked_source=mask,
                       rms_effect_mm=np.sqrt(np.mean(change ** 2)),
                       effect_rmse_mm=np.sqrt(np.mean((effect - change[:, :, None]) ** 2)),
                       xy_rmse_mm=np.sqrt((sq.mean() + sq[:, :, :, :1].mean()) / 2))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for the source checks")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    opt = parser.parse_args()
    torch.set_num_threads(1)
    h = inputs()
    opt.out.mkdir(exist_ok=True, parents=True)
    save(opt.out / "sources.csv", list(source_rows(h)))
    save(opt.out / "masks.csv", list(masks(h)))
