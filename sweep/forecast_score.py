"""All terminal effects. Compare losses within family before bootstrapping."""

import argparse
from pathlib import Path

import numpy as np
from common import FIT, LOADS, TILES, bank, key, lower, paired, save


def score(data, forecasts, out):
    # family, load, contrast, repeat, world, command, coordinate
    xy = paired(data["xy"][FIT:].astype(float)) * 1000
    change = xy[..., 0, :, 0] - xy[..., 1, :, 0]
    pred = {"zero": np.zeros((1, 32, 3, 12, 8))}
    endpoints = {}
    for name, value in forecasts.items():
        assert value.shape == ((1 if name == "ridge" else 5), 32, 3, 12, 8, 2)
        assert np.isfinite(value).all()
        pred[name] = value[:, :, :, :1, :, 0] - value[..., 0]
        endpoints[name] = np.stack([np.broadcast_to(value[:, :, :, :1], value.shape), value], 4)
    rows, details, aggregate = [], [], []
    for label, idx in [("all", slice(None)), ("command2", slice(2, 3))]:
        losses = {
            m: ((est[..., None, idx] - change[None, ..., idx]) ** 2).mean((-1, -2))
            for m, est in pred.items()
        }
        for name, est in pred.items():
            loss = losses[name]
            err = loss.mean(0)
            raw = (
                ((endpoints[name][:, :, :, :, None, :, idx] - xy[None, ..., idx, :]) ** 2).mean(
                    (-1, -2, -3, -4)
                )
                if name != "zero"
                else None
            )
            effects = {b: losses[b].mean(0) - err for b in ("zero", "ridge", "sensor")}
            low = {b: lower(z) for b, z in effects.items()}
            for l, k in np.ndindex(len(LOADS), len(TILES)):
                sl = np.s_[:, l, k]
                per_fit = np.sqrt(loss[:, :, l, k].mean(1))
                row = dict(
                    **key(l, k),
                    actions=label,
                    model=name,
                    rmse_mm=per_fit.mean(),
                    rms_predicted_mm=np.sqrt((est[:, :, l, k, idx] ** 2).mean((1, 2))).mean(),
                    endpoint_xy_rmse_mm=""
                    if raw is None
                    else np.sqrt(raw[:, :, l, k].mean(1)).mean(),
                )
                for b, z in effects.items():
                    row[b + "_minus_model_mm2"] = z[sl].mean()
                    row[b + "_lower_mm2"] = low[b][l, k]
                if not k:
                    assert np.max(per_fit) < 1.0e-10
                rows.append(row)
                for j, u in enumerate(per_fit):
                    details.append(
                        dict(
                            **key(l, k),
                            actions=label,
                            model=name,
                            fit=j + 62181 if len(per_fit) > 1 else "",
                            rmse_mm=u,
                        )
                    )
            aggregate.append(
                dict(
                    actions=label,
                    model=name,
                    rmse_mm=np.sqrt(loss.mean((1, 2, 3))).mean(),
                    wins_zero=int((effects["zero"].mean(0) > 1e-10).sum()),
                    wins_ridge=int((effects["ridge"].mean(0) > 1e-10).sum()),
                    supported_zero=int((low["zero"] > 1e-10).sum()),
                    supported_ridge=int((low["ridge"] > 1e-10).sum()),
                    xy_rmse_mm="" if raw is None else np.sqrt(raw.mean((1, 2, 3))).mean(),
                )
            )
    save(out / "models.csv", rows)
    save(out / "fits.csv", details)
    save(out / "summary.csv", aggregate)
    for r in aggregate:
        print(r)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("bank", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("files", type=Path, nargs="+")
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    forecasts = {}
    for file in a.files:
        with np.load(file) as r:
            forecasts.update(r)
    score(bank(a.bank), forecasts, a.out)
