"""Common scores on the held-out development families. No model selection."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from memory import BUDGET, CA, EV, NA, PATHS, SEEDS, TR, Data, W, ridge, twin
from train import METHODS, RANK, Model, energy

GOALS = np.array([[0, 0], [100, 0], [180, -70], [180, 70], [250, 0]], "f")
END = -26  # x at the last frame in a flattened 8 by 26 trajectory
NOISE = torch.randn(2 * 128, 64, RANK, generator=torch.Generator().manual_seed(8070))


def write(out, file, rows):
    with open(out / (file + ".csv"), "w", newline="") as h:
        w = csv.DictWriter(h, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow(
                {
                    k: f"{v:.9g}" if isinstance(v, (float, np.floating)) else v
                    for k, v in row.items()
                }
            )


def group(x):
    return x.reshape(-1, 2, *x.shape[1:]).mean(1)


def costs(poses):
    return np.linalg.norm(poses[:, :, None] * 1000 - GOALS, axis=-1)


def regret(estimated, truth):
    best = estimated.argmin(1)
    return (np.take_along_axis(truth, best[:, None, :], 1)[:, 0] - truth.min(1)).mean(1)


def summary(d, raw):
    pred = d.physical(raw)[EV]
    true = d.y[EV]
    diff = pred - true
    rm = lambda x: np.sqrt(np.mean(x.astype(float) ** 2))
    return {
        "raw_mse": np.mean((raw[EV] - d.raw[EV]) ** 2),
        "xy_rmse_mm": 1000 * rm(diff[..., :2]),
        "rpy_rmse_rad": rm(diff[..., 3:6]),
        "gyro_rmse": rm(diff[..., 6:9]),
        "accel_rmse": rm(diff[..., 9:12]),
        "joint_rmse_rad": rm(diff[..., 12:]),
        "end_x_mae_mm": 1000 * abs(diff[:, :, -1, 0]).mean(),
        "regret_mm": regret(costs(pred[:, :, -1, :2]), costs(true[:, :, -1, :2])).mean(),
    }


def intervals(d, raw, std, which, method, seed):
    # Simultaneous coverage for the two paired surfaces, separately by layout for command 2.
    err = np.abs(raw[:, 2, END] - d.raw[:, 2, END]) * d.scale[0] * 1000
    sigma = np.maximum(std[:, 2] * d.scale[0] * 1000, 0.25)
    scores = (err[CA] / sigma[CA]).reshape(-1, 2).max(1)
    k = int(np.ceil(0.9 * (len(scores) + 1)))
    radius = np.sort(scores)[k - 1] * sigma[EV]
    inside = err[EV] <= radius
    hit = d.reached(which)[EV, :, -1].any(-1).sum(1)
    ans = []
    for label, idx in [
        ("all", hit >= 0),
        ("none", hit == 0),
        ("some", (hit > 0) & (hit < 3)),
        ("all_three", hit == 3),
    ]:
        if idx.sum() == 0:
            continue
        assert np.array_equal(idx, twin(idx))
        ans.append(
            {
                "method": method,
                "seed": seed,
                "layout": which,
                "contact": label,
                "families": int(idx.sum() / 2),
                "width_mm": 2 * radius[idx].mean(),
                "mae_mm": err[EV][idx].mean(),
                "coverage": inside[idx].mean(),
                "paired_coverage": inside[idx].reshape(-1, 2).all(1).mean(),
                "model_sd_mm": std[EV, 2][idx].mean() * d.scale[0] * 1000,
            }
        )
    return ans


@torch.no_grad()
def predict(net, x, swap=False):
    m, u, h, a = net(torch.as_tensor(x), swap=swap)
    return tuple(v.numpy() for v in (m, u, h, a))


def net_for(d, root, method, seed):
    model = Model(method, d.dec)
    model.load_state_dict(
        torch.load(root / "fits" / f"{method}-{seed}.pt", map_location="cpu", weights_only=True)
    )
    return model.eval()


def pack(d, method, m, u):
    if method == "direct":
        return m, u, m @ d.pc[:W].T / d.sd[:W], u @ d.pc[:W].T / d.sd[:W]
    return m @ d.dec, u @ d.dec, m, u


def measure(d, method, m, u):
    raw, fac, z, _uz = pack(d, method, m, u)
    score = energy(
        torch.tensor(raw[EV]), torch.tensor(fac[EV]), torch.tensor(d.raw[EV]), NOISE
    ).numpy()
    sd = np.linalg.norm(fac[:, :, :, END], axis=1)
    res = dict(energy=score.mean(), latent_mse=((z[EV] - d.z[EV]) ** 2).mean(), **summary(d, raw))
    return raw, sd, group(score), res


def paired(scores, out):
    base = np.array(scores["sensor"])
    rng = np.random.default_rng(855122)
    i = rng.integers(len(base), size=(10000, len(base), 1))
    j = rng.integers(base.shape[1], size=(10000, 1, base.shape[1]))
    rows = []
    for name, other in scores.items():
        if name == "sensor":
            continue
        delta = np.array(other) - base
        lo, hi = np.quantile(delta[i, j].mean((1, 2)), [0.025, 0.975])
        rel = 100 * delta.mean() / np.mean(other)
        wins = int((delta.mean(1) > 0).sum())
        rows.append(
            {
                "control": name,
                "control_energy": np.mean(other),
                "sensor_energy": base.mean(),
                "gain": delta.mean(),
                "gain_pct": rel,
                "lo95": lo,
                "hi95": hi,
                "better_fits": wins,
                "meets_margin": bool((rel >= 5) & (wins >= 4) & (lo > 0)),
            }
        )
    write(out, "paired", rows)


def simple(d, x):
    flat = x.reshape(len(x), -1)
    z = flat / np.sqrt(flat.shape[1])
    dist = (z * z).sum(1)[:, None] + (z[TR] * z[TR]).sum(1) - 2 * z @ z[TR].T
    mean = np.zeros_like(d.raw)
    pred = ridge(flat[TR], d.raw[TR].reshape(TR.stop, -1))(flat).reshape(d.raw.shape)
    return {"action_mean": mean, "nearest": d.raw[TR][dist.argmin(1)], "ridge": pred}


def run(root, out):
    torch.set_num_threads(1)
    out.mkdir(exist_ok=True, parents=True)
    d = Data(root / "families")
    write(
        out,
        "families",
        [
            {
                "family": f,
                "split": "train" if f < 256 else "cal" if f < 320 else "development",
                "sha256": h,
            }
            for f, h in enumerate(d.hashes)
        ],
    )
    inputs = {k: d.history(k) for k in [*PATHS, *BUDGET, "medium", "blind"]}
    rows = []
    cal = []
    scores = {}
    relocation = []
    for name, raw in simple(d, inputs["primary"]).items():
        _, sd, score, r = measure(d, "direct", raw, np.zeros((len(raw), RANK, NA, 208), "f"))
        rows.append(dict(method=name, seed=0, layout="primary", **r))
        cal.extend(intervals(d, raw, sd, "primary", name, 0))
        scores[name] = [score]
    for s in SEEDS:
        print("Scoring", s, flush=True)
        for method in METHODS:
            net = net_for(d, root, method, s)
            for label, x in inputs.items():
                if (
                    method not in ("sensor", "disagree", "command")
                    and label in PATHS
                    and label != "primary"
                ):
                    continue
                m, u, _h, _a = predict(net, x)
                raw, sd, score, r = measure(d, method, m, u)
                rows.append(dict(method=method, seed=s, layout=label, **r))
                if label == "primary":
                    scores.setdefault(method, []).append(score)
                if label in ("primary", "medium", "blind", *BUDGET):
                    cal.extend(intervals(d, raw, sd, label, method, s))
                if label in ("primary", "partial", "repeat") and method in (
                    "sensor",
                    "command",
                    "disagree",
                ):
                    alt = predict(net, x, swap=True)
                    if method == "command":
                        np.testing.assert_array_equal(m, alt[0])
                    *_, b = measure(d, method, *alt[:2])
                    rows.append(dict(method=method, seed=s, layout=label + "_exchange", **b))
                if label == "seven" and method == "sensor":
                    # Relocate the record physically in storage. The reader knows the path order.
                    for j in range(7):
                        perm = np.insert(np.arange(6), j, 6)
                        store = x[:, :, perm].copy()
                        ordered = store[:, :, np.argsort(perm)]
                        np.testing.assert_array_equal(x, ordered)
                        store[:, :, j, :-6] = 0
                        masked = store[:, :, np.argsort(perm)]
                        np.testing.assert_array_equal(masked, twin(masked))
                        b = predict(net, masked)
                        _, _, _, ab = measure(d, method, *b[:2])
                        relocation.append(
                            {
                                "seed": s,
                                "slot": j,
                                "raw_mse": r["raw_mse"],
                                "masked_mse": ab["raw_mse"],
                                "delta": ab["raw_mse"] - r["raw_mse"],
                            }
                        )
    paired(scores, out)
    write(out, "scores", rows)
    write(out, "intervals", cal)
    write(out, "relocation", relocation)
    table = []
    for key in dict.fromkeys((r["layout"], r["method"]) for r in rows):
        sub = [r for r in rows if (r["layout"], r["method"]) == key]
        table.append(
            dict(
                layout=key[0],
                method=key[1],
                fits=len(sub),
                **{k: np.mean([r[k] for r in sub]) for k in list(rows[0])[3:]},
            )
        )
    write(out, "mean", table)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    run(a.root, a.out)
