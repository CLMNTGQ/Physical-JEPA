"""1A. Frozen signed tile-effect audit. All coordinates in the tables are forward mm."""

import argparse
import csv
import gzip
import io
from pathlib import Path

import numpy as np
import torch
from evaluate import net_for, predict, write
from memory import EV, SEEDS, TR, Data, W, ridge

WIDTHS = (1, 8, 16, 32, 208)
BASIS = Path(__file__).resolve().parents[2] / "results/microduck"


def rms(a, axis=None):
    return np.sqrt(np.mean(a * a, axis=axis))


def contrast(v):
    assert len(v) == 256
    return (v[::2].astype(float) - v[1::2]) * 1000.0


def reconstruct(raw, pc, k):
    basis = pc[:k].astype(float)
    return (raw.astype(float) @ basis.T) @ basis


def check_transform(d, root):
    with open(BASIS / "families.csv") as f:
        assert [x["sha256"] for x in csv.DictReader(f)] == d.hashes
    with np.load(root / "fits" / "training.npz") as f:
        for name in ("pc", "sd", "center", "scale", "mean", "std"):
            np.testing.assert_array_equal(getattr(d, name), f[name])
    np.testing.assert_allclose(d.pc.astype(float) @ d.pc.T, np.eye(208), atol=2e-7)
    assert W == 16 and EV.start == 640 and EV.stop == 896


def forecast(d, root):
    # A and B have different physical histories but are never joined during inference.
    x = d.history()
    flat = x.reshape(len(x), -1)
    model = ridge(flat[TR], d.raw[TR].reshape(TR.stop, -1))

    def separate(fn):
        first, second = (fn(x[EV][j::2].copy()) for j in (0, 1))
        return np.stack((first, second), 1).reshape(256, 8, 208)

    def forward(net, v, kind):
        m = predict(net, v)[0]
        return m @ d.dec if kind == "sensor" else m

    def reg(v):
        return model(v.reshape(len(v), -1)).reshape(-1, 8, 208)

    r = separate(reg)
    out = {"ridge": [(0, r)], "ridge_projected_16": [(0, reconstruct(r, d.pc, 16))]}
    for kind in ("sensor", "direct"):
        out[kind] = []
        for s in SEEDS:
            net = net_for(d, root, kind, s)
            y = separate(lambda v, n=net, k=kind: forward(n, v, k))
            out[kind].append((s, y))
    return out


def corr(a, b):
    if np.std(a) == 0 or np.std(b) == 0:
        return ""
    return np.corrcoef(a, b)[0, 1]


def run(root, out):
    torch.set_num_threads(1)
    out.mkdir(exist_ok=True, parents=True)
    d = Data(root / "families")
    check_transform(d, root)
    prompts = forecast(d, root)
    obs = contrast(d.y[EV, ..., 0])
    assert np.count_nonzero(obs[:, [0, 5]]) == 0

    # Subtract at double precision in unstandardized space. Offsets cancel.
    def decode(v):
        return contrast(v[..., ::26]) * float(d.scale[0])

    kpred = {name: np.stack([decode(a) for _, a in models]) for name, models in prompts.items()}
    kpred["zero"] = np.zeros_like(obs[None])
    hat = kpred["sensor"]
    full = d.raw[EV]
    proj = {k: decode(reconstruct(full, d.pc, k)) for k in WIDTHS}
    np.testing.assert_allclose(proj[208], obs, rtol=0, atol=1.0e-5)
    np.testing.assert_allclose(proj[16], decode(d.z[EV] @ d.dec), rtol=0, atol=3e-5)
    for k in WIDTHS:
        assert not np.count_nonzero(proj[k][:, [0, 5]])
    # Confirm the complete timeline and each terminal comparator before interpreting residuals.
    with open(BASIS / "time_course.csv") as f:
        for t, line in enumerate(csv.DictReader(f)):
            for metric, arr in [
                ("true_rms_mm", obs[None]),
                ("predicted_rms_mm", hat),
                ("gap_rmse_mm", hat - obs),
            ]:
                np.testing.assert_allclose(
                    rms(arr[:, :, 2, t], axis=1).mean(), float(line[metric]), atol=3e-5
                )
    with open(BASIS / "tile_effect.csv") as f:
        for row in csv.DictReader(f):
            key = row["method"]
            if key not in prompts or row["layout"] != "primary":
                continue
            idx = [s for s, _ in prompts[key]].index(int(row["seed"]))
            np.testing.assert_allclose(
                rms(kpred[key][idx, :, 2, -1] - obs[:, 2, -1]), float(row["gap_rmse_mm"]), atol=3e-5
            )
    mean = hat.mean(0)
    # One row per pair, action, horizon and width. A neural model exists only for k=16.
    with open(out / "projection_audit.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "family",
                "action",
                "horizon_s",
                "width",
                "truth_mm",
                "reconstructed_mm",
                "projection_error_mm",
                "mean_prediction_mm",
                "mean_latent_error_mm",
                "mean_total_error_mm",
            ]
        )
        for i, a, t in np.ndindex(obs.shape):
            y = obs[i, a, t]
            h = mean[i, a, t]
            for k in WIDTHS:
                rec = proj[k][i, a, t]
                fields = [f"{v:.7g}" for v in (h, h - rec, h - y)] if k == 16 else ["", "", ""]
                w.writerow(
                    [
                        320 + i,
                        a,
                        (t + 1) / 5,
                        k,
                        f"{y:.7g}",
                        f"{rec:.7g}",
                        f"{rec - y:.7g}",
                        *fields,
                    ]
                )
    # Each separate model's signed estimates, never an ensemble for the published scores.
    with open(out / "projection_predictions.csv.gz", "wb") as file:
        with (
            gzip.GzipFile(filename="", mode="wb", fileobj=file, mtime=0) as g,
            io.TextIOWrapper(g) as stream,
        ):
            w = csv.writer(stream, lineterminator="\n")
            w.writerow(
                [
                    "family",
                    "action",
                    "horizon_s",
                    "fit",
                    "sensor_mm",
                    "direct_mm",
                    "ridge_mm",
                    "ridge_projected_16_mm",
                ]
            )
            for j, s in enumerate(SEEDS):
                for i, a, t in np.ndindex(obs.shape):
                    w.writerow(
                        [
                            320 + i,
                            a,
                            (t + 1) / 5,
                            s,
                            *[
                                f"{kpred[key][idx, i, a, t]:.10g}"
                                for key, idx in [
                                    ("sensor", j),
                                    ("direct", j),
                                    ("ridge", 0),
                                    ("ridge_projected_16", 0),
                                ]
                            ],
                        ]
                    )
    widths = []
    fits = []
    summary = []
    extra = []
    for a in range(8):
        for t in range(8):
            meta = {"action": a, "horizon_s": (t + 1) / 5}
            y = obs[:, a, t]
            for k in WIDTHS:
                r = proj[k][:, a, t]
                widths.append(
                    {
                        **meta,
                        "width": k,
                        "truth_rms_mm": rms(y),
                        "reconstructed_rms_mm": rms(r),
                        "projection_rmse_mm": rms(r - y),
                        "correlation": corr(y, r),
                        "max_abs_error_mm": abs(r - y).max(),
                    }
                )
            r = proj[16][:, a, t]
            ep = r - y
            # Verify the cross term on each start, for every fitted model.
            v = hat[:, :, a, t]
            el = v - r
            cross = 2 * ep * el
            np.testing.assert_allclose(ep**2 + el**2 + cross, (v - y) ** 2, atol=1e-10)
            measured = []
            for j, s in enumerate(SEEDS):
                stats = {
                    "truth_rms_mm": rms(y),
                    "reconstructed_rms_mm": rms(r),
                    "predicted_rms_mm": rms(v[j]),
                    "projection_rmse_mm": rms(ep),
                    "latent_rmse_mm": rms(el[j]),
                    "total_rmse_mm": rms(v[j] - y),
                    "projection_mse_mm2": np.mean(ep**2),
                    "latent_mse_mm2": np.mean(el[j] ** 2),
                    "cross_mm2": np.mean(cross[j]),
                    "total_mse_mm2": np.mean((v[j] - y) ** 2),
                }
                fits.append({**meta, "seed": s, **stats})
                measured.append(stats)
            summary.append(
                {**meta, **{key: np.mean([r[key] for r in measured]) for key in measured[0]}}
            )
            for key, allv in kpred.items():
                values = allv[:, :, a, t]
                loss = (values - y) ** 2
                diff = (v - y) ** 2 - loss
                fam = diff.mean(0)
                extra.append(
                    {
                        **meta,
                        "method": key,
                        "mean_fit_rmse_mm": rms(values - y, axis=1).mean(),
                        "predicted_rms_mm": rms(values, axis=1).mean(),
                        "sensor_minus_method_mse_mm2": fam.mean(),
                        "family_se_mm2": fam.std(ddof=1) / np.sqrt(len(fam)),
                        "min_fit_rmse_mm": rms(values - y, axis=1).min(),
                        "max_fit_rmse_mm": rms(values - y, axis=1).max(),
                    }
                )
    # Post hoc pooled diagnostic. Each family contributes one mean difference.
    terminal = []
    t = obs[:, :, -1]
    ref = (hat[:, :, :, -1] - t) ** 2
    for name, pred in {**kpred, "true_projection_16": proj[16][None]}.items():
        v = pred[:, :, :, -1]
        loss = (v - t) ** 2
        diff = (ref - loss).mean((0, 2))
        rs = [corr(x, t[:, 2]) for x in v[:, :, 2]] if name != "zero" else [""]
        terminal.append(
            dict(
                method=name,
                n_families=len(t),
                mean_fit_rmse_mm=np.sqrt(loss.mean((1, 2))).mean(),
                sensor_minus_method_mse_mm2=diff.mean(),
                family_se_mm2=diff.std(ddof=1) / np.sqrt(len(diff)),
                action2_min_correlation=min(rs),
                action2_max_correlation=max(rs),
            )
        )
    for filename, rows in [
        ("projection_terminal", terminal),
        ("projection_widths", widths),
        ("projection_fits", fits),
        ("projection_errors", summary),
        ("projection_controls", extra),
    ]:
        write(out, filename, rows)
    print("All checks passed. Maximum full-rank residual (mm)", abs(proj[208] - obs).max())
    print("Command 2, t=1.6 s", summary[23])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, default=BASIS)
    a = p.parse_args()
    run(a.root, a.out)
