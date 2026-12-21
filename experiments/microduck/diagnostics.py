"""Secondary, exploratory analyses on the same simulated families."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch
from bank import INDEX
from evaluate import costs, group, net_for, predict, write
from memory import EV, NA, SEEDS, TR, Data, ridge, twin
from scipy.stats import rankdata, spearmanr
from simulator import COMMANDS


def auc(label, v):
    y = label.astype(bool)
    n = y.sum()
    if not n or n == len(y):
        return float("nan")
    return (rankdata(v)[y].sum() - n * (n + 1) / 2) / (n * (len(v) - n))


def actions(d, out):
    summary = []
    collisions = []
    exposure = []
    y = d.y[EV]
    raw = d.raw[EV]
    for a, (vx, vy, omega) in enumerate(COMMANDS):
        h = d.h[EV][::2, a]
        gap = (y[::2, a, -1, 0] - y[1::2, a, -1, 0]) * 1000
        summary.append(
            {
                "action": a,
                "vx": vx,
                "vy": vy,
                "yaw_rate": omega,
                "hit": int((h <= 80).sum()),
                "mean_x_mm": 1000 * y[:, a, -1, 0].mean(),
                "median_x_mm": 1000 * np.median(y[:, a, -1, 0]),
                "twin_x_rms_mm": np.sqrt((gap**2).mean()),
                "twin_x_abs_mm": abs(gap).mean(),
                "above_5mm": int((abs(gap) > 5).sum()),
                "min_up": d.posture[EV, a].min(),
            }
        )
        for name, s in [
            ("by_0.8", h <= 40),
            ("0.8_to_1.2", (h > 40) & (h <= 60)),
            ("1.2_to_1.6", (h > 60) & (h <= 80)),
            ("never", h > 80),
        ]:
            if s.any():
                exposure.append(
                    {
                        "action": a,
                        "contact_by": name,
                        "families": s.sum(),
                        "x_rms_gap_mm": np.sqrt(np.mean(gap[s] ** 2)),
                        "x_abs_gap_mm": abs(gap[s]).mean(),
                    }
                )
    best = costs(y[:, :, -1, :2]).argmin(1)
    for name in [
        "weak",
        "placebo",
        "strong",
        "blind",
        "medium",
        "primary",
        "seven",
        "partial",
        "distinct",
    ]:
        x = d.history(name)[EV]
        same = (x[::2] == x[1::2]).all((1, 2, 3))
        hit = d.reached(name)[EV][::2, :, -1].any(-1).sum(1)
        for a in range(NA):
            diff = raw[::2, a] - raw[1::2, a]
            dx = (y[::2, a, -1, 0] - y[1::2, a, -1, 0]) * 1000
            collisions.append(
                {
                    "layout": name,
                    "action": a,
                    "identical": same.sum(),
                    "any_contact": (hit > 0).sum(),
                    "all_contact": (hit == x.shape[1]).sum(),
                    "identical_with_different_future": int((same & (diff != 0).any(1)).sum()),
                    "ambiguous_goal_families": int((same & (best[::2] != best[1::2]).any(1)).sum()),
                    "raw_floor": np.mean(diff**2 * same[:, None]) / 4,
                    "x_floor_mm2": np.mean(dx**2 * same) / 4,
                }
            )
    write(out, "actions", summary)
    write(out, "limits", collisions)
    write(out, "exposure", exposure)


def sensor_features(x):
    obs = x[:, :, -1, :-6].reshape(len(x), -1, 2, 8, 20)
    # Magnitude and changes in standardized accelerations, rates and encoders.
    return np.concatenate(
        [np.mean(obs, 3), np.std(obs, 3), np.std(np.diff(obs, axis=3), 3)], -1
    ).reshape(len(x), -1)


def contact(d, root, out):
    # Within one fixed command menu, ask whether action 1 touched the far tile on path A.
    x = d.history("medium")
    hit = d.reached("medium")[:, 0, -1, 1]
    y = d.y[:, 2, -1, 0] * 1000
    entered = d.hit[:, INDEX[2, 0, 1]]
    rows = []
    risks = []

    def record(label, seed, v):
        v = v.ravel()[EV]
        rows.append(
            {
                "input": label,
                "seed": seed,
                "positive_families": int(hit[EV][::2].sum()),
                "auc": auc(hit[EV], v),
                "paired_mean_auc": auc(hit[EV][::2], group(v)),
            }
        )

    def readout(label, seed, feat):
        record(label, seed, ridge(feat[TR], hit[TR, None])(feat))

    readout("proprioception", 0, x.reshape(len(x), -1))
    features = sensor_features(x)
    readout("sensor_moments", 0, features)

    def risk(label, seed, mu, spread):
        # Quantities are per family and aggregate over both material settings.
        err = group(((mu - y[EV, None]) ** 2).mean(1))
        sd = group(spread.mean(1))
        rowsel = [
            ("all", entered[320:] >= 0),
            ("miss", entered[320:] > 80),
            ("early", entered[320:] <= 60),
            ("late", (entered[320:] > 60) & (entered[320:] <= 80)),
        ]
        for name, s in rowsel:
            if s.sum() < 2:
                continue
            risks.append(
                {
                    "input": label,
                    "seed": seed,
                    "group": name,
                    "families": s.sum(),
                    "x_rmse_mm": np.sqrt(err[s].mean()),
                    "predicted_sd_mm": sd[s].mean(),
                    "rho_sd_squared_error": spearmanr(sd[s], err[s]).statistic,
                }
            )

    # Local empirical spread control in observable motion summaries.
    f = features.astype(float)
    dist = (f[EV] ** 2).sum(1)[:, None] + (f[TR] ** 2).sum(1) - 2 * f[EV] @ f[TR].T
    nn = y[TR][np.argsort(dist, axis=1)[:, :20]]
    risk("moments_20nn", 0, nn.mean(1, keepdims=True), nn.std(1, keepdims=True))
    for seed in SEEDS:
        for method in ("sensor", "command"):
            net = net_for(d, root, method, seed)
            m, u, h, a = predict(net, x)
            readout(method + "_memory", seed, h.reshape(len(h), -1))
            sd = np.linalg.norm(u[:, :, 2] @ d.dec[:, -26], axis=1) * d.scale[0] * 1000
            record(method + "_negative_spread", seed, -sd)
            record(method + "_path_A_weight", seed, a[:, 0, 2])

            def terminal(m, u):
                return (
                    (m[:, 2] @ d.dec[:, -26] * d.scale[0] + d.center[2, -1, 0]) * 1000,
                    np.linalg.norm(u[:, :, 2] @ d.dec[:, -26], axis=1) * d.scale[0] * 1000,
                )

            mu, sigma = terminal(m, u)
            risk(method + "_clean", seed, mu[EV, None], sigma[EV, None])
            for kind in ("iid", "offset"):
                rg = np.random.default_rng(4110)
                trials = []
                for _ in range(8):
                    v = x[EV].copy()
                    shape = (128, 3, 3, 2, 8, 20) if kind == "iid" else (128, 1, 1, 1, 1, 20)
                    noise = np.repeat(rg.standard_normal(shape).astype("f"), 2, axis=0)
                    v[..., :-6].reshape(256, 3, 3, 2, 8, 20)[:] += 0.1 * noise
                    trials.append(terminal(*predict(net, v)[:2]))
                mu, sigma = np.stack(trials, axis=-1)
                risk(method + "_" + kind, seed, mu, sigma)
    write(out, "readouts", rows)
    write(out, "risk", risks)


def shift(d, root, out):
    # Expected loss under a controlled material switch AFTER the reference episodes.
    # No interpolation of physics. Both queried trajectories are separately integrated.
    x = d.history("primary")
    xf = x.reshape(len(x), -1)
    y = d.raw
    peer = twin(y)
    rows = []

    def report(method, seed, raw):
        for p in (1.0, 0.75, 0.5, 0.25, 0.0):
            r = raw[EV]
            t = y[EV]
            b = peer[EV]
            mse = p * (r - t) ** 2 + (1 - p) * (r - b) ** 2
            floor = p * (1 - p) * (t - b) ** 2
            rows.append(
                {
                    "method": method,
                    "seed": seed,
                    "retention": p,
                    "raw_mse": mse.mean(),
                    "x2_rmse_mm": np.sqrt(mse[:, 2, -26].mean()) * d.scale[0] * 1000,
                    "privileged_floor": floor.mean(),
                    "excess": mse.mean() - floor.mean(),
                }
            )

    for p in (1.0, 0.75, 0.5):
        target = (p * y[TR] + (1 - p) * peer[TR]).reshape(TR.stop, -1)
        est = ridge(xf[TR], target)(xf).reshape(y.shape)
        report("ridge_" + str(p), 0, est)
    report("mean", 0, np.zeros_like(y))
    # Oracle knows both branches and their historical association. No learned ranking.
    report("privileged_0.75", 0, 0.75 * y + 0.25 * peer)
    report("privileged_0.5", 0, 0.5 * y + 0.5 * peer)
    for s in SEEDS:
        m = predict(net_for(d, root, "sensor", s), x)[0]
        report("sensor", s, m @ d.dec)
    write(out, "shift", rows)


def gaps(d, root, out):
    """Can any predictor recover the actual change when only the pad changes?"""
    rows = []
    for label in ("weak", "placebo", "strong", "medium", "primary"):
        x = d.history(label)
        y = d.y[EV]
        true = (y[::2, 2, -1, 0] - y[1::2, 2, -1, 0]) * 1000

        def add(model, s, p, label=label, true=true, y=y):
            pred = d.physical(p)[EV]
            gap = (pred[::2, 2, -1, 0] - pred[1::2, 2, -1, 0]) * 1000
            rows.append(
                {
                    "layout": label,
                    "method": model,
                    "seed": s,
                    "delta_rms_mm": np.sqrt((gap**2).mean()),
                    "gap_rmse_mm": np.sqrt(((true - gap) ** 2).mean()),
                    "true_rms_mm": np.sqrt((true**2).mean()),
                    "x_rmse_mm": 1000 * np.sqrt(((pred[:, 2, -1, 0] - y[:, 2, -1, 0]) ** 2).mean()),
                }
            )

        for method in ("sensor", "command", "direct", "disagree", "cnp"):
            for s in SEEDS:
                m = predict(net_for(d, root, method, s), x)[0]
                add(method, s, m if method == "direct" else m @ d.dec)
        flat = x.reshape(len(x), -1)
        add("ridge", 0, ridge(flat[TR], d.raw[TR].reshape(TR.stop, -1))(flat).reshape(d.raw.shape))
        add("action_mean", 0, np.zeros_like(d.raw))
    write(out, "tile_effect", rows)


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    data = Data(a.root / "families")
    actions(data, a.out)
    contact(data, a.root, a.out)
    shift(data, a.root, a.out)
    gaps(data, a.root, a.out)
