"""Exact noiseless identification under unknown stiffness, damping, gain and zero."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd
from dynamics import MM, PANELS, Panel, Q, T, features, response
from scipy.integrate import solve_ivp
from scipy.optimize import linprog

# Variables are scaled body and support settings, followed by s=100/k.
E = np.eye(9)
D = np.array([row for p in (1, 2, 3) for row in [E[p + 4] - E[0], E[p + 4] - E[p], E[4] - E[p]]])
TARGET = E[4] - E[0]
BOX = np.vstack(
    [
        E[:8] - np.array([3] * 4 + [6] * 4)[:, None] * E[8],
        np.array([1] * 4 + [4] * 4)[:, None] * E[8] - E[:8],
    ]
)


def invert(h):
    """Only noiseless records. No engagement flags or settings as arguments."""
    x = h.z[:, 0, 0, 0, :3]
    ratio = (x[:, 2] - x[:, 1]) / (x[:, 1] - x[:, 0])
    tau = -T[0] / np.log(ratio)
    b = (x[:, 1] - x[:, 0]) / (0.55 * ratio * (1 - ratio))
    offset = h.z[..., 0, 0] - (0.55 * b * (1 - ratio))[:, None, None]
    v = h.u[..., 1] * b[:, None, None]
    y = h.z[..., 1, -1] - offset
    free = v * (-np.expm1(-1 / tau[:, None, None]))
    on = y < free - 1e-11
    lo, hi = np.zeros_like(y), free.copy()
    for _ in range(50):
        mid = (lo + hi) / 2
        small = response(mid, v, tau[:, None, None], 1.0)[..., 0] < y
        lo, hi = np.where(small, mid, lo), np.where(small, hi, mid)
    gap = np.where(on, (lo + hi) / 2, free)
    bounds = np.column_stack(
        [
            np.maximum.reduce([np.full_like(b, 100 / 110), 100 * tau / 40, b / 1.04]),
            np.minimum.reduce([np.full_like(b, 100 / 90), 100 * tau / 30, b / 0.96]),
        ]
    )
    return tau, b, offset, gap, on, bounds


def extrema(h):
    tau, b, zero, gap, on, bounds = invert(h)
    w = np.empty((len(h.u), 2, 9))
    for j in range(len(h.u)):
        m, g = on[j].ravel(), gap[j].ravel()
        for side, sign in enumerate((1, -1)):
            res = linprog(
                sign * TARGET,
                A_ub=np.vstack([BOX, -D[~m]]),
                b_ub=np.r_[np.zeros(16), -g[~m]],
                A_eq=D[m],
                b_eq=g[m],
                bounds=[(None, None)] * 8 + [tuple(bounds[j])],
                method="highs",
                options={"primal_feasibility_tolerance": 1e-9},
            )
            if not res.success:
                raise RuntimeError(res.message)
            w[j, side] = res.x
    assert (w @ BOX.T).max() < 1e-8
    s = w[..., 8]
    for v, lo, hi in [
        (100 / s, 90, 110),
        (tau[:, None] * 100 / s, 30, 40),
        (b[:, None] / s, 0.96, 1.04),
    ]:
        assert v.min() >= lo - 1e-7 and v.max() <= hi + 1e-7
    g = (w @ D.T).reshape(len(w), 2, 3, 3, 1)
    replay = response(
        g, h.u[:, None] * b[:, None, None, None, None], tau[:, None, None, None, None]
    )
    err = np.abs(replay + zero[:, None, :, :, None, None] - h.z[:, None]).max()
    assert err < 1e-8 and np.abs(zero).max() <= 0.1 + 1e-8
    span = w @ TARGET
    targets = response(span[..., None], Q * b[:, None, None], tau[:, None, None])
    width = MM * (targets[:, 1, :, -1] - targets[:, 0, :, -1])
    assert width.min() > -1e-7
    return width, on, err, span


def run(out):
    if not __debug__:
        raise RuntimeError("Assertions required")
    f = Panel(256, 912001)
    rows, resolve, counts = [], {}, {}
    original = f.history("intermediate")
    twin = f.history("mirror")
    assert np.array_equal(original.u, twin.u) and np.array_equal(original.ids, twin.ids)
    assert np.all((np.abs(original.z - twin.z).max((2, 3, 4)) > 1e-10).sum(1) == 1)
    ode = []
    for j in range(8):
        for u in Q:
            g, b, t = f.gap()[j] * f.s[j], f.b[j], f.tau[j]
            y = solve_ivp(
                lambda _, x, b=b, u=u, g=g, t=t: (b * u - x - 3 * np.maximum(x - g, 0)) / t,
                (0, 1),
                [0.0],
                t_eval=T,
                rtol=1e-11,
                atol=1e-13,
                max_step=0.01,
            )
            ode.append(np.abs(y.y[0] - response(g, b * u, t)).max())
    assert max(ode) < 1e-8
    for name in PANELS:
        h = f.history(name, False)
        width, on, err, span = extrema(h)
        true = f.s * f.gap()
        assert np.all((span[:, 0] <= true + 1e-8) & (span[:, 1] >= true - 1e-8))
        assert np.all(width[:, 0] < 1e-7)
        resolve[name] = width[:, -1] < 1e-7
        counts[name] = on.sum((1, 2))
        shift = abs(features(f.history(name)) - features(f.history(name, offset=False))).max()
        assert shift < 1e-12
        for a, u in enumerate(Q):
            rows.append(
                {
                    "panel": name,
                    "query_N": u,
                    "n": f.n,
                    "identified": (width[:, a] < 1e-7).sum(),
                    "mean_span_mm": width[:, a].mean(),
                    "mean_contacts": counts[name].mean(),
                    "max_replay_error_mm": MM * err,
                    "max_ode_error_mm": MM * max(ode),
                    "max_offset_feature_change": shift,
                }
            )
    discord = resolve["intermediate"] ^ resolve["mirror"]
    assert np.array_equal(counts["weak"], counts["strong"])
    assert resolve["strong"].all() and not resolve["weak"].any() and discord.mean() >= 0.75
    out.mkdir(exist_ok=True, parents=True)
    t = pd.DataFrame(rows)
    t["discordant_twins"] = discord.sum()
    t.to_csv(out / "feasibility.csv", index=False, float_format="%.11g")
    print(t[t.query_N == 6.2].to_string(index=False))


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args().out)
