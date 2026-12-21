"""Audit the measured result, the ablations and the controls on saved fits."""

import hashlib
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from dynamics import EVAL, SEEDS, SIGMA, N, Panel, Q, embed, features
from mechanical import linearize
from score_panel import METHODS, TWIN, cutoff, energy, noises, restore, tensor


@torch.no_grad()
def check(cache, source):
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    weights = pd.read_csv(source / "weights.csv")
    assert set(zip(weights.model, weights.seed, strict=True)) == {
        (k, s) for k in METHODS for s in SEEDS
    }
    for r in weights.itertuples():
        path = cache / f"{r.model}-{r.seed}.pt"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == r.sha256
    fit = pd.read_csv(source / "fits.csv")
    mean = pd.read_csv(source / "scores.csv").set_index(["model", "panel"])
    for (model, panel), v in fit.groupby(["model", "panel"]):
        row = mean.loc[model, panel]
        assert len(v) == (1 if model == "mechanical" else len(SEEDS))
        np.testing.assert_allclose(v[row.index].mean(), row, atol=1e-8, equal_nan=True)
    paired = (
        fit[fit.panel == "paired"]
        .pivot(index="seed", columns="model", values="energy")
        .loc[list(SEEDS)]
    )
    d = paired.command_gate - paired.reliability
    fx = pd.read_csv(source / "effects.csv")
    row = fx[
        (fx.contrast == "paired") & (fx.metric == "energy") & (fx.reference == "command_gate")
    ].iloc[0]
    assert (d > 0).sum() == row.positive_fits and abs(d.mean() - row.gain) < 1e-9
    # Match the right path regardless of name or array order. The query never occurs.
    f = Panel(N, EVAL)
    s = f.history(TWIN[0])
    t = f.history(TWIN[1])
    ii, jj = s.ids[..., 0], s.ids[..., 1]
    assert not ((ii == ii[:, :1, :1]) & (jj == jj[:, :1, 2:])).any()
    assert np.array_equal(s.ids, t.ids) and np.array_equal(s.u, t.u)
    np.testing.assert_allclose(s.z - f.history(TWIN[0], False).z, SIGMA * f.eps[f.perm], atol=1e-12)
    assert np.all((np.abs(s.z - t.z).max((2, 3, 4)) > 1e-10).sum(1) == 1)
    x, x2 = (tensor(features(v)) for v in (s, t))
    assert torch.equal(x[..., 32:], x2[..., 32:])
    # All eleven columns of the physical control, including nuisance parameters.
    u = s.u[:12].reshape(12, 9, 2)
    p = np.full((len(u), 11), 0.1)
    j = linearize(p, u)[1]
    for i, step in enumerate(np.eye(11) * 1e-5):
        numeric = (linearize(p + step, u)[0] - linearize(p - step, u)[0]) / 2e-5
        np.testing.assert_allclose(numeric.reshape(len(u), -1), j[..., i], atol=1e-7)
    perm = [2, 0, 1]
    Y = f.targets()
    assert Y.shape == (N, len(Q), 16)
    z = embed(Y)
    for seed in SEEDS:
        eps = noises(seed)[1]
        cand = restore("reliability", seed, cache)
        ctrl = restore("command_gate", seed, cache)
        blind = restore("no_query", seed, cache)
        assert torch.equal(ctrl.scores(x), ctrl.scores(x2))
        assert torch.equal(blind.scores(x), blind.scores(x)[..., :1].expand(-1, -1, 8))
        torch.testing.assert_close(ctrl(x[:12], eps[:12]), ctrl(x[:12], eps[:12], exchange=x2[:12]))
        a = cand(x[:12], eps[:12])
        torch.testing.assert_close(a, cand(x[:12, perm], eps[:12]), atol=3e-6, rtol=1e-5)
        # Recompute the energy in an independent form, using only unordered pairs.
        b = a.double().numpy()
        scores = []
        for v, y in zip(b, z[:12], strict=True):
            residual = v - y
            error = residual[:, 1:] - residual[:, :1]
            first = np.sqrt((error * error).mean((1, 2))).mean()
            i, k = np.triu_indices(len(v), 1)
            second = np.sqrt(((error[i] - error[k]) ** 2).mean((1, 2))).mean()
            scores.append(first - 0.5 * second)
        np.testing.assert_allclose(scores, energy(b, z[:12]), atol=1e-12)
        # No outcome is used by this shape check. Quantile is the 923rd of 1024.
        exact = np.zeros((N, 2, 8, 16))
        exact[:, 0, -1, -1], exact[:, 1, -1, -1] = -1.0, 1.0
        mock = np.zeros_like(Y)
        mock[:, -1, -1] = np.arange(1, N + 1) * np.sqrt(2.0)
        assert np.isclose(cutoff(exact, mock), 923.0)
    probe = pd.read_csv(source / "probe_fits.csv")
    control = probe[probe.stage.isin(["all_commands", "unchanged_paths"])]
    assert len(control) == 20 and (control.paired_rank == 0.5).all()
    print(
        "Verified weights, schedule, nuisance gradients, paired means, ablations, energy and calibration."
    )


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True)
    a = p.parse_args()
    check(a.cache, a.source)
