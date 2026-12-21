"""Capacity, goal prediction and substitution on walking outcomes only."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from evaluate import GOALS, costs, regret, write
from memory import CA, EV, NA, NT, SIZE, TR, Data, ridge


def features(root, d):
    x = d.history("primary")
    yield "three_paths", x.reshape(len(x), -1)
    # Same path A, same command (2), same instant. No visible label for pad identity.
    end = x[:, 0, :, :-6].reshape(len(x), 3, 2, NT, 20)[:, :, -1, -1]
    yield "one_frame_sensors", end.reshape(len(x), -1)
    vis = np.stack([np.load(root / "visual" / f"{i:04d}.npy") for i in range(SIZE)])
    assert vis.shape == (SIZE, 4, 36, 48) and vis.dtype == np.uint8
    images = vis[:, [[0, 1, 2], [0, 1, 3]]].reshape(len(x), -1).astype("f")
    images -= images[TR].mean(0)
    images /= images[TR].std()
    yield "one_frame_render", images


def study(root, out):
    d = Data(root / "families")
    rows = []
    controls = []
    for channel, x in features(root, d):
        for stop in (4, 8):
            # Neither target embedding nor the outcome cost can see beyond this horizon.
            y = d.raw[:, :, : stop * 26]
            z = y[TR].reshape(-1, y.shape[2]).astype(float)
            val, vec = np.linalg.eigh(z.T @ z / len(z))
            true = costs(d.y[:, :, stop - 1, :2])
            label = true.reshape(len(y), -1)
            raw = ridge(x[TR], y[TR].reshape(TR.stop, -1))(x).reshape(y.shape)
            pos = d.center[:, stop - 1, :2] + raw[:, :, -26:-24] * d.scale[:2]
            for label_name, pred in [
                ("action_mean", np.broadcast_to(true[TR].mean(0), true.shape)),
                ("cost_64", ridge(x[CA], label[CA])(x).reshape(true.shape)),
                ("cost_256", ridge(x[TR], label[TR])(x).reshape(true.shape)),
                ("trace_cost", costs(pos)),
            ]:
                controls.append(
                    {
                        "inputs": channel,
                        "horizon": 0.2 * stop,
                        "method": label_name,
                        "regret_mm": regret(pred[EV], true[EV]).mean(),
                        "two_action_regret_mm": regret(
                            pred[EV][:, [0, 2]], true[EV][:, [0, 2]]
                        ).mean(),
                    }
                )
            # Fixed PCA axes. Initial predictor uses 64 train families, update uses all 256.
            for width in (1, 8, 16, 32):
                P = vec[:, -width:][:, ::-1].astype("f") / np.sqrt(val[-width:][::-1].astype("f"))
                target = (y @ P).reshape(len(x), -1)
                old = ridge(x[:128], target[:128])(x)
                new = ridge(x[TR], target[TR])(x)
                decoder = ridge(old[CA], label[CA])
                refit = ridge(new[CA], label[CA])
                for name, forecast, read in [
                    ("original", old, decoder),
                    ("updated", new, decoder),
                    ("refit", new, refit),
                    ("privileged_substitution", target, refit),
                ]:
                    cost = read(forecast[EV]).reshape(-1, NA, len(GOALS))
                    rows.append(
                        {
                            "inputs": channel,
                            "horizon": 0.2 * stop,
                            "width": width,
                            "method": name,
                            "latent_mse": np.mean((forecast[EV] - target[EV]) ** 2),
                            "cost_rmse_mm": np.sqrt(np.mean((cost - true[EV]) ** 2)),
                            "regret_mm": regret(cost, true[EV]).mean(),
                            "two_action_regret_mm": regret(
                                cost[:, [0, 2]], true[EV][:, [0, 2]]
                            ).mean(),
                        }
                    )
    write(out, "decisions", controls)
    write(out, "transfer", rows)


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    study(args.root, args.out)
