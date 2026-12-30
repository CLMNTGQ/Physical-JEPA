"""Generate and freeze all capsule forecasts using only training and reference traces."""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
import torch

from codec import calibrated, open_parameters, seal_parameters, RATES
from panels_capsule import ACTIONS, CASES, N, PANELS, PILOT, both_assignments, save
from experiment import source, training
from ident_inverse import local, templates, MASS, STIFFNESS, RELAXATION
from dynamics import simulate
from learner import load_model, METHODS, SEEDS
from models import features, scaled, squared, SCALE
from predict import kernels


def digest(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def neural(net, reader, raw=False):
    """Expose the seam between the trained per-trace encoder and the predictor."""
    def represent(x):
        if raw:
            return x.reshape(len(x), 3, 50)
        return net.encoder(scaled(x)).flatten(-2).numpy().astype(float)

    def predict(z):
        if raw:
            z = net.encoder((z.double()/SCALE).float().reshape(-1, 3, 2, 25)).flatten(-2)
        pair = torch.cat((z[:, :1].expand(-1, 2, -1), z[:, 1:]), dim=-1)
        speeds = net.speeds.view(1, 1, 3, 1).expand(len(z), 2, -1, -1)
        return net.predictor(torch.cat((pair.unsqueeze(2).expand(-1, -1, 3, -1), speeds), -1))

    def apply(x):
        y = predict(torch.tensor(x, dtype=torch.float64 if raw else torch.float32))
        return reader(y.numpy().astype(float))

    x = represent(training()[0])
    z = torch.tensor(x, dtype=torch.float64 if raw else torch.float32, requires_grad=True)
    y = predict(z)
    # The frozen reader is affine. Only its 200 ms slope affects allocation.
    weight = reader(np.eye(y.shape[-1]))[:, 9] - reader(np.zeros((1, y.shape[-1])))[0, 9]
    d = (y[:, 0]-y[:, 1]).double() @ torch.tensor(weight)
    grad = torch.stack([torch.autograd.grad(t.sum(), z, retain_graph=True)[0]
                        for t in d.unbind(1)], dim=2).detach().numpy()
    return represent, apply, x, grad


def kernel_gradients():
    """Analytic 200 ms derivatives in mm per mm for the three archived regressors."""
    x, y = training()
    u = features(x)
    z = y.reshape(-1, 75)[:, 9::25]
    dist = squared(u, u)
    width = 2*np.median(dist)
    k = np.exp(-dist/width)
    beta = np.linalg.solve(k+.01*np.eye(len(k)), z-z.mean(0))
    diff = k[:, ::2] - k[:, 1::2]
    gram = diff[::2] - diff[1::2]
    pair = np.linalg.solve(gram+.01*np.eye(len(gram)), z[::2]-z[1::2])
    signed = np.stack((pair, -pair), axis=1).reshape(len(u), 3)
    v = u-u.mean(0)
    linear = np.linalg.solve(v.T@v+.01*np.eye(v.shape[1]), v.T@(z-z.mean(0)))

    def combine(g):
        g = g.reshape(len(x), 2, 3, 100)/SCALE
        return np.stack((g[:, 0, :, :50]-g[:, 1, :, :50],
                         g[:, 0, :, 50:], -g[:, 1, :, 50:]), axis=1)

    def derivative(coeff):
        parts = []
        for column in coeff.T:
            w = k*column
            parts.append(2./width*(w@u-w.sum(1, keepdims=True)*u))
        return combine(np.stack(parts, axis=1))

    return {"kernel": derivative(beta), "signed_kernel": derivative(signed),
            "linear": combine(np.broadcast_to(linear.T, (len(u), 3, len(linear))))}


def estimate(history, body):
    """Fit one object at a time against four equations, without a case label."""
    fits, errors = [], []
    for law in range(4):
        grid = templates(law)[0 if body else 1]
        params, err = local(grid, history, [MASS] if body else [STIFFNESS, RELAXATION])
        fits.append(params)
        errors.append(err)
    index = np.argmin(errors, axis=0)
    params = np.asarray(fits)[index, np.arange(len(history))]
    return params if body else np.column_stack((index, params))


def mechanical(body, supports):
    law, k, tau = np.moveaxis(supports, -1, 0)
    return simulate(body[:, :, None], k[..., None], tau[..., None], ACTIONS, law[..., None])


def learned(backend, data):
    represent, predict, x, grad = backend
    bc = calibrated(x[:, 0], grad[:, 0])
    sc = calibrated(x[:, 1:].reshape(-1, x.shape[-1]), grad[:, 1:].reshape(-1, 3, x.shape[-1]))

    def join(body, supports):
        b, s = both_assignments(body, supports.reshape(N, 2, -1))
        return predict(np.concatenate((b[:, None], s), axis=1))

    h = represent(data)
    bodies, supports = h[:, 0], h[:, 1:].reshape(2*N, -1)
    yield "full", 0, join(bodies, supports), None
    for key in bc:
        b, s = bc[key], sc[key]
        body = b.seal(bodies)
        support = s.seal(supports)
        # Reassignment operates on immutable symbols before decoding.
        bb, ss = both_assignments(body, support.reshape(N, 2, -1))
        restored = np.concatenate((b.open(bb)[:, None],
                                   s.open(ss.reshape(4*N, -1)).reshape(2*N, 2, -1)), axis=1)
        yield *key, predict(restored), (body, support, b.widths, s.widths)


def solver(data):
    from codec import mechanical_widths
    mass = estimate(data[:, 0], True)
    supports = estimate(data[:, 1:].reshape(-1, 2, 25), False)
    yield "full", 0, mechanical(*both_assignments(mass, supports.reshape(N, 2, 3))), None
    for bits in RATES:
        b = seal_parameters(mass, True, bits)
        s = seal_parameters(supports, False, bits)
        bb, ss = both_assignments(b, s.reshape(N, 2, -1))
        future = mechanical(open_parameters(bb, True, bits),
                            open_parameters(ss.reshape(4*N, -1), False, bits).reshape(2*N, 2, 3))
        yield "parameters", bits, future, (b, s, mechanical_widths(True, bits),
                                           mechanical_widths(False, bits))


def backends(folder):
    for name in METHODS:
        for seed in SEEDS:
            net, reader = load_model(folder, name, seed)
            yield name, seed, neural(net, reader)
            if name == "interventions":
                yield "sensor_jepa", seed, neural(net, reader, raw=True)
    fn = kernels()
    for name, grad in kernel_gradients().items():
        def raw(x):
            return x.reshape(len(x), 3, 50)

        def predict(x, name=name):
            return fn(x.reshape(-1, 3, 2, 25))[name]

        yield name, "", (raw, predict, raw(training()[0]), grad)
    yield "mechanics", "", None


def run(folder, dest):
    torch.set_num_threads(1)
    dest.mkdir(parents=True, exist_ok=True)
    records, checks = [], []
    with (PILOT/"results/fits.csv").open() as f:
        archived = {(r["mode"], r["threshold"], r["model"], r["seed"]): r["sha256"]
                    for r in csv.DictReader(f)}
    with np.load(folder/"predictions.npz", allow_pickle=False) as archive:
        previous = {m: archive[m][:, [CASES.index(p) for p in PANELS]]
                    for m in (*METHODS, "kernel", "signed_kernel", "linear")}
    for name, seed, backend in backends(folder):
        for j, panel in enumerate(PANELS):
            rows = solver(source(*panel)) if backend is None else learned(backend, source(*panel))
            for kind, bits, y, packets in rows:
                if y.shape != (2*N, 2, 3, 25) or not np.isfinite(y).all():
                    raise ValueError("Invalid prediction")
                if kind == "full" and backend is not None:
                    old = "interventions" if name == "sensor_jepa" else name
                    ref = previous[old][SEEDS.index(seed) if seed else 0, j]
                    sha = digest(ref[:N].astype("<f8"))
                    if sha != archived[panel[0], str(panel[1]), old, str(seed)]:
                        raise ValueError(f"Unverified reference for {old}/{seed}")
                    np.testing.assert_allclose(y, ref, rtol=0, atol=1e-9)
                    checks.append(dict(panel=panel[0], model=name, seed=seed, original_sha256=sha,
                                       max_abs_mm=np.max(abs(y-ref))))
                key = f"{panel[0]}_{name}_{seed}_{kind}_{bits}"
                prediction = np.asarray(y[:, 0]-y[:, 1], dtype="<f8")
                np.save(dest/(key+".npy"), prediction)
                row = dict(panel=panel[0], model=name, seed=seed, allocation=kind, bits=bits,
                           key=key, sha256=digest(prediction))
                if packets is not None:
                    body, support, wb, ws = packets
                    row.update(body_codes=len(np.unique(body, axis=0)),
                               support_codes=len(np.unique(support, axis=0)),
                               body_bits=sum(wb), support_bits=sum(ws),
                               packet_sha256=digest(np.concatenate((body, support))))
                records.append(row)
        print("Sealed", name, seed, flush=True)
    keys = list(records[1].keys())
    save(dest/"predictions.csv", ({k: row.get(k, "") for k in keys} for row in records))
    save(dest/"replay.csv", checks)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("models", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    run(args.models, args.output)
