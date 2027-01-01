"""Training-only target and predictor comparisons at fixed deployment cost."""
import numpy as np
import torch

from panel import ROLES
from allocation import signature
from controls import outer
from metric_path import normalized
from repeats import repeat_metrics
from train import Batch, forward_train, model_for
from model import spread

STEPS = 96
FITS = ("stable", "ema", "unpaired", "frozen", "vector", "signed")
ARMS = ("local", "first", "second", "mean", "coordinate", "cross", "ridge",
        "frozen", "ema", "unpaired", "stable", "stable_mean",
        "pred_frozen", "pred_vector", "pred_signed", "pred_stable")


def unit(z):
    z = z-z.mean(tuple(range(z.ndim-1)), keepdim=True)
    return z/z.square().mean().sqrt().clamp_min(1e-12)


def fit(batch, views, seed, kind):
    if kind not in FITS:
        raise ValueError(kind)
    net = model_for(seed, 3)
    optimizer = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], lr=.003)
    direct = kind in ("vector", "signed")
    for _ in range(STEPS):
        with torch.no_grad():
            goal = batch.y if direct else unit(net.teacher(views)).mean(0)
        pred, penalty, _, _ = forward_train(net, batch)
        diff = pred-goal
        loss = .05*penalty
        if kind != "signed":
            loss = loss+diff.square().mean()
        if kind != "unpaired":
            loss = loss+(batch.p @ diff).square().mean()
        if kind == "stable":
            online = net.encoder(views)
            disagreement = batch.p @ (online[0]-online[1])
            loss = loss+.25*(disagreement.square().mean()+spread(online.flatten(0, 2)))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5., error_if_nonfinite=True)
        optimizer.step()
        if not direct and kind != "frozen":
            net.update_teacher(.98)
    net.eval()
    with torch.no_grad():
        pred = forward_train(net, batch)[0]
        teacher = unit(net.teacher(views))
        initial = model_for(seed, 3).teacher
        change = sum((x-y).square().sum() for x, y in zip(initial.parameters(), net.teacher.parameters()))
        if bool(change > 0) != (not direct and kind != "frozen"):
            raise ArithmeticError("wrong teacher update")
        return teacher.numpy(), pred.numpy(), float(change.sqrt())


def kernel(x, edges, y):
    i, j = edges.T
    z = outer(x[0, i], x[1, j])
    return np.linalg.solve(z.T @ z+.01*np.eye(25), z.T) @ y


def slopes(x, edges, signals, role):
    f = signature(edges, signals, role)
    return np.linalg.pinv(x-x.mean(0), rcond=1e-10) @ (f-f.mean(0))


def coord(a, b):
    denom = abs(a)+abs(b)
    return (abs(b)*a+abs(a)*b)/np.where(denom > 0, denom, 1.)


def dictionaries(study, seed):
    data = study.data
    batch = Batch(data)
    views = torch.as_tensor(study.repeats)
    x = np.stack((data.bodies[:, 0, :4], data.supports[:, 0, :4]))
    i, j = data.observed.T
    z = outer(x[0, i], x[1, j])
    ridge = kernel(x, data.observed, study.repeats)
    # Fit the single deployment reader directly on the two-view mean.
    reader = kernel(x, data.observed, data.y)
    np.testing.assert_allclose(reader, ridge.mean(0), atol=1e-10)
    outputs = {"cross":study.repeats, "ridge":z @ ridge}
    changed = []
    for kind in FITS:
        teacher, pred, delta = fit(batch, views, seed, kind)
        if kind in ("frozen", "ema", "stable", "unpaired"):
            outputs[kind] = teacher
        if "pred_"+kind in ARMS:
            outputs["pred_"+kind] = pred[None]
        changed.append(delta)

    metrics, spectra = [], []
    for role, local in zip(ROLES, x):
        results = {"local":np.eye(4)}
        eigenvalues = {}
        for name, pair in outputs.items():
            ab = [slopes(local, data.observed, value, role) for value in pair]
            if len(ab) == 1:
                results[name] = ab[0] @ ab[0].T
                continue
            a, b = ab
            avg, raw, projected = repeat_metrics(a, b)
            eigenvalues[name] = np.linalg.eigvalsh(raw)
            results[name] = projected
            if name == "cross":
                h = coord(a, b)
                results.update(first=a @ a.T, second=b @ b.T, coordinate=h @ h.T, mean=avg)
            if name == "stable":
                results["stable_mean"] = avg
        if set(results) != set(ARMS):
            raise ArithmeticError("missing metric")
        metrics.append([normalized(results[name]) for name in ARMS])
        spectra.append([eigenvalues.get(name, np.zeros(4)) for name in ARMS])
    return x, reader, np.array(metrics).transpose(1, 0, 2, 3), np.array(spectra), np.array(changed)
