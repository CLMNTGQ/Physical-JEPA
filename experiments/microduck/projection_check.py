"""Recompute 1A scores from committed signed rows alone and draw the diagnostic."""

import argparse
import csv
import gzip
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load(folder, name):
    f = folder / ("projection_" + name + ".csv")
    stream = gzip.open(str(f) + ".gz", "rt") if name == "predictions" else f.open()
    with stream:
        return list(csv.DictReader(stream))


def numbers(rows, key, shape):
    return np.array([float(r[key]) if r[key] else np.nan for r in rows]).reshape(shape)


def check(root):
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    rows = load(root, "audit")
    raw = load(root, "predictions")
    raw.sort(
        key=lambda r: (int(r["family"]), int(r["action"]), float(r["horizon_s"]), int(r["fit"]))
    )
    err = load(root, "errors")
    fits = load(root, "fits")
    widths = load(root, "widths")
    ctl = load(root, "controls")
    shape = (128, 8, 8, 5)
    assert (
        len(rows) == len(raw) == 40960
        and len(err) == 64
        and len(fits) == len(widths) == len(ctl) == 320
    )

    def close(x, y):
        np.testing.assert_allclose(x, y, atol=5e-6, rtol=3e-6)

    for k, target in [
        ("family", np.arange(320, 448)[:, None, None, None]),
        ("action", np.arange(8)[None, :, None, None]),
        ("horizon_s", np.arange(1, 9)[None, None, :, None] / 5),
    ]:
        want = np.broadcast_to(target, shape)
        np.testing.assert_array_equal(numbers(rows, k, shape), want)
        np.testing.assert_array_equal(numbers(raw, k, shape), want)
    np.testing.assert_array_equal(
        numbers(rows, "width", shape), np.broadcast_to([1, 8, 16, 32, 208], shape)
    )
    np.testing.assert_array_equal(
        numbers(raw, "fit", shape), np.broadcast_to(np.arange(62181, 62186), shape)
    )
    y = numbers(rows, "truth_mm", shape)
    r = numbers(rows, "reconstructed_mm", shape)
    assert np.isfinite(y).all() and np.isfinite(r).all()
    np.testing.assert_array_equal(y, np.broadcast_to(y[..., :1], shape))
    close(r - y, numbers(rows, "projection_error_mm", shape))
    assert np.max(abs(numbers(rows, "projection_error_mm", shape)[..., -1])) < 1e-5
    assert (y[:, [0, 5]] == 0).all() and (r[:, [0, 5]] == 0).all()

    def rms(x):
        return np.sqrt(np.mean(x * x, axis=0))

    close(rms(r - y), numbers(widths, "projection_rmse_mm", shape[1:]))
    h = numbers(raw, "sensor_mm", shape)
    t = y[..., 0]
    target = r[..., 2]
    for k, v in [
        ("mean_prediction_mm", h.mean(-1)),
        ("mean_latent_error_mm", h.mean(-1) - target),
        ("mean_total_error_mm", h.mean(-1) - t),
    ]:
        obs = numbers(rows, k, shape)
        assert np.isnan(obs[..., [0, 1, 3, 4]]).all()
        close(v, obs[..., 2])
    p = (target - t)[..., None]
    residual = h - target[..., None]
    close(p + residual, h - y)
    for key, v in [
        ("projection_mse_mm2", p * p + np.zeros_like(residual)),
        ("latent_mse_mm2", residual * residual),
        ("cross_mm2", 2 * p * residual),
        ("total_mse_mm2", (h - y) ** 2),
    ]:
        close(v.mean(0), numbers(fits, key, shape[1:]))
        close(v.mean(0).mean(-1), numbers(err, key, (8, 8)))

    def score(key):
        return numbers(err, key, (8, 8))

    close(
        score("projection_mse_mm2") + score("latent_mse_mm2") + score("cross_mm2"),
        score("total_mse_mm2"),
    )
    close(score("truth_rms_mm"), rms(t))
    close(score("reconstructed_rms_mm"), rms(target))
    close(score("predicted_rms_mm"), rms(h).mean(-1))
    terminal = {r["method"]: r for r in load(root, "terminal")}
    controls = {}
    for name in ["sensor", "direct", "ridge", "ridge_projected_16", "zero"]:
        val = numbers(raw, name + "_mm", shape) if name != "zero" else np.zeros_like(y)
        s = rms(val - y).mean(-1)
        matched = [v for v in ctl if v["method"] == name]
        close(s, numbers(matched, "mean_fit_rmse_mm", (8, 8)))
        controls[name] = s
        close(
            np.sqrt(((val - y) ** 2)[:, :, -1].mean((0, 1))).mean(),
            float(terminal[name]["mean_fit_rmse_mm"]),
        )
        if name != "zero":
            rs = [np.corrcoef(u, t[:, 2, -1])[0, 1] for u in val[:, 2, -1].T]
            close(
                [min(rs), max(rs)],
                [float(terminal[name]["action2_" + k + "_correlation"]) for k in ("min", "max")],
            )
    close(controls["sensor"], score("total_rmse_mm"))
    print("Verified 40,960 projection rows, 40,960 forecast rows and all 64 command-time cells.")
    return score, controls


def plot(root):
    score, control = check(root)
    plt.rcParams.update(
        {
            "font.size": 10,
            "text.color": "#172639",
            "axes.labelcolor": "#324356",
            "axes.edgecolor": "#b9c3cf",
            "xtick.color": "#324356",
            "ytick.color": "#324356",
        }
    )
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.4, 4.7), gridspec_kw={"width_ratios": [1, 1.14]})
    fig.subplots_adjust(left=0.064, right=0.987, bottom=0.18, top=0.75, wspace=0.24)
    fig.text(0.064, 0.913, "How much of the tile effect survives?", fontsize=18, weight="bold")
    fig.text(
        0.064,
        0.85,
        "MicroDuck in MuJoCo   /   128 development families   /   forward travel on A minus B   /   five paired fits",
        color="#52667a",
    )
    for ax in (a, b):
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", color="#e4e9ef")
        ax.set_axisbelow(True)
        ax.set_ylim(-0.22, 6.45)
    a.set_title("A    Effect magnitude  ·  command 2", loc="left", weight="bold", pad=10)
    ts = np.arange(1, 9) / 5
    for name, k, c, m in [
        ("Measured", "truth", "#163859", "o"),
        ("PCA 16 from true future", "reconstructed", "#00867b", "s"),
        ("Forecast", "predicted", "#c45217", "^"),
    ]:
        v = score(k + "_rms_mm")[2]
        a.plot(ts, v, "-", color=c, label=name, marker=m, ms=5, lw=2)
        a.text(1.63, v[-1], f"{v[-1]:.2f}", va="center", color=c, weight="bold")
    a.set(
        xlim=(0.14, 1.84), xticks=ts, xlabel="Time from command onset (s)", ylabel="RMS effect (mm)"
    )
    a.legend(frameon=False, loc="upper left", fontsize=9)
    b.set_title("B    Signed effect error at 1.6 s", loc="left", weight="bold", pad=10)
    for off, name, k, c, m in [
        (-0.18, "Zero", "zero", "#6b7b90", "x"),
        (0, "Ridge", "ridge", "#00867b", "D"),
        (0.18, "Forecast", "sensor", "#c45217", "o"),
    ]:
        b.scatter(np.arange(8) + off, control[k][:, -1], label=name, marker=m, s=36, color=c)
    b.set(xticks=range(8), xlabel="Command index", ylabel="RMSE (mm)")
    b.legend(ncol=3, loc="upper center", frameon=False, fontsize=9)
    fig.text(
        0.064,
        0.032,
        "The projection uses the entire true trajectory. It cannot serve as an online measurement. Commands 0 and 5 have zero measured effect.",
        fontsize=9,
        color="#52667a",
    )
    fig.savefig(root / "projection.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "folder",
        type=Path,
        nargs="?",
        default=Path(__file__).resolve().parents[2] / "results/microduck",
    )
    plot(p.parse_args().folder)
