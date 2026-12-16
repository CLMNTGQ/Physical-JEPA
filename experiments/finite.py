"""Exact population neural optimization and a separate sampled spectral fit.

Run from repository root with OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1.
The target sees only Y,U,V1,V2. Context sees L10,L01,L00,T,S1,S2,c.
"""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CUT = (2968559/4605822)**(1/3)
GRID = [0., .5, .8, .85, CUT, .88, .95, 1.]
OBS = np.array(list(product((-1, 0, 1), *[(-1, 1)]*3)), dtype=float)
RECORD = np.array(list(product((-1, 1), repeat=6)), dtype=float)
X = np.column_stack([np.repeat(RECORD, 2, axis=0), np.tile([1., -1.], 64)])
H = RECORD[:, :3].prod(1)
F = 2*OBS[:, 0]**2-1
COST = OBS[:, 0]**2
MU = X[:, 3:6]*.9
MU[:, 0] *= X[:, 6]
PY = (1 + .5*X[:, :3].prod(1)[:, None]*X[:, 6:7]*F)/(2*(1+COST))
LAW = PY*((1+MU[:, None, :]*OBS[None, :, 1:])/2).prod(2)
MASS = LAW.mean(0)
assert np.allclose(LAW.sum(1), 1) and np.allclose(MASS@F, 0)
HALF = (LAW[::2]-LAW[1::2])/2


def center_ops():
    """Conditional centering after deletion. Last physical edge has no marker."""
    ops = []
    for edge in range(3):
        keep = np.delete(RECORD, [edge, 4+edge] if edge < 2 else [edge], axis=1)
        same = (keep[:, None] == keep[None, :]).all(2)
        ops.append(np.eye(64)-same/same.sum(1, keepdims=True))
    return np.mean(ops, 0)


C = center_ops()


def cross(t, within=False):
    same = (RECORD[:, None, :3] == RECORD[None, :, :3]).all(2)
    copy = ((1+t*RECORD[:, None, 3:]*RECORD[None, :, 3:])/2).prod(2)
    kernel = copy*same
    assert np.allclose(kernel.sum(1), 1)
    return HALF.T @ (kernel if within else C@kernel) @ HALF / 64


def metrics(z, pred, gap, err):
    """Exhaustive decision audit. Population linear cost projection, no history bypass."""
    zc = z-MASS@z
    gram = zc.T@(MASS[:, None]*zc)
    v = np.linalg.solve(gram, zc.T@(MASS*F))
    share = v@gram@v
    # The forecast order is A, B and positive gap chooses B.
    delta = ((pred[::2]-pred[1::2])@v)/2
    sign = np.where(np.abs(delta) < 1e-10, 0., np.sign(delta))
    wrong = (1-sign*H)/2
    # Conditional independent nuisance redraw, including fair decisions at ties.
    q = (sign.reshape(8, 8).mean(1)+1)/2
    return dict(share=share, regret=.0625+.5*wrong.mean(),
                flip=np.mean(2*q*(1-q)), deficit=gap, mse=err)


def network(job, *, inspect_fit=None):
    """Full-batch integration of the loss on the finite support, without eigenvector input."""
    import torch
    from torch import nn
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    method, t, k, seed, steps = job
    torch.manual_seed(1100+seed)
    x, y, mass, law = map(torch.as_tensor, (X, OBS, MASS, LAW))
    def mlp(inp):
        return nn.Sequential(nn.Linear(inp, 48), nn.Tanh(), nn.Linear(48, 48),
                             nn.Tanh(), nn.Linear(48, k))
    model = mlp(7)
    target = mlp(4)
    if method == 'free':
        # Same initial function as the MLP. Release weight sharing over
        # the 24 target states. Deployment predictor remains unchanged.
        class Free(nn.Module):
            def __init__(self, value):
                super().__init__()
                self.values = nn.Parameter(value.detach().clone())

            def forward(self, _):
                return self.values
        target = Free(target(y))
    opt = torch.optim.Adam(list(model.parameters())+list(target.parameters()), lr=.004)
    gamma = 0 if method == 'predict' else 13
    op = cross(t, method == 'within')
    reward = torch.as_tensor(op)
    # Exploratory path-dependence test. All schedules finish with 800 updates
    # at the same t and reset Adam at that boundary, preserving both towers.
    if method in ('start0', 'start1', 'constant'):
        initial_t = t if method == 'constant' else float(method[-1])
        reward = torch.as_tensor(cross(initial_t))
    c = torch.as_tensor(C)
    def forward():
        if method == 'direct':
            z = torch.as_tensor(F).reshape(-1, 1)
        else:
            out = target(y)
            out = out-mass@out
            chol = torch.linalg.cholesky(out.T@(mass[:, None]*out))
            z = torch.linalg.solve_triangular(chol, out.T, upper=False).T
        p = model(x)
        m = law@z
        base = k+((p-2*m)*p).sum()/len(x)
        if method == "paired":
            g, d = (p[::2]-p[1::2])/2, (m[::2]-m[1::2])/2
            loss = base + gamma*(g*(c@(g-2*d))).sum()/64
        else:
            loss = base-gamma*(z*(reward@z)).sum()
        return loss, z, p, m
    if method in ('start0', 'start1', 'constant'):
        for _ in range(400):
            opt.zero_grad(set_to_none=True)
            forward()[0].backward()
            opt.step()
        opt = torch.optim.Adam(list(model.parameters())+list(target.parameters()), lr=.004)
        reward = torch.as_tensor(op)
    # Post hoc diagnostic. Optimize z under exact conditional means, then
    # refit the same freshly initialized predictor. This uses privileged
    # distributional knowledge so it never enters a fair method ranking.
    if method == 'profile':
        tutor = torch.as_tensor(LAW.T@LAW/len(X) + gamma*op)
        zopt = torch.optim.Adam(target.parameters(), lr=.004)
        for i in range(steps):
            if i in (steps*3//4, steps*9//10):
                zopt.param_groups[0]['lr'] *= .25
            zopt.zero_grad(set_to_none=True)
            z = forward()[1]
            score = (z*(tutor@z)).sum()
            (-score).backward()
            zopt.step()
        for parameter in target.parameters():
            parameter.requires_grad_(False)
    for i in range(steps):
        if i in (steps*3//4, steps*9//10):
            opt.param_groups[0]['lr'] *= .25
        opt.zero_grad(set_to_none=True)
        loss = forward()[0]
        loss.backward()
        opt.step()
    with torch.no_grad():
        loss, z, p, m = (a.numpy() for a in forward())
    assert np.allclose(z.T@(MASS[:, None]*z), np.eye(k), atol=1e-7)
    operator = LAW.T@LAW/len(X) + gamma*op
    spectrum = np.linalg.eigvalsh(operator/np.sqrt(MASS[:, None]*MASS))
    top = spectrum[-k:].sum()
    gap = top-np.trace(z.T@operator@z) if method != 'direct' else 0
    assert gap > -1e-7
    row = dict(method=method, t=t, k=k, seed=seed, **metrics(
        z, p, gap, ((p-m)**2).sum()/len(p)))
    # Optional post-fit audit. All training and original metrics are complete.
    if inspect_fit is not None:
        return inspect_fit(row, z, p, m)
    return row


def sampled(seed, t, n):
    """Draw n independent physical groups, each yielding 2 replicas x 2 contexts x 2 plans."""
    rng = np.random.default_rng(8150+seed)
    def fair(shape):
        return rng.choice([-1, 1], size=shape)
    edge = rng.integers(3, size=n)
    rows = np.arange(n)
    physical = fair((n, 2, 3))
    physical[:, 1] = physical[:, 0]
    physical[rows, 1, edge] = fair(n)
    a = fair((n, 2, 3))
    b = np.where(rng.random(a.shape) < t, a, fair(a.shape))
    u = np.stack([a, b], 1)
    # Share all retained markers across the records within each replica.
    for j in range(3):
        same = edge != j-1
        u[same, :, 1, j] = u[same, :, 0, j]
    rec = np.concatenate([np.repeat(physical[:, None], 2, axis=1), u], -1)
    key = ((rec+1)//2) @ (2**np.arange(5, -1, -1))
    inputs = 2*key[..., None]+np.array([0, 1])
    hidden = physical.prod(2)[:, None, :]*np.where(rng.random((n, 2, 2)) < .9, 1, -1)
    prob = .5 + (5/16)*hidden[..., None]*np.array([1., -1.])
    y = (rng.random(prob.shape) < prob)*fair(prob.shape)
    indicators = u[..., None, :]*np.array([[1, 1, 1], [-1, 1, 1]])
    indicators *= np.where(rng.random(indicators.shape) < .95, 1, -1)
    outputs = 8*(y+1)+((indicators+1)//2)@np.array([4, 2, 1])
    return inputs, outputs


def empirical(job):
    """Eliminate an unconstrained categorical predictor, then solve the empirical trace problem."""
    seed, t, n = job
    ix, iy = sampled(seed, t, n)
    counts = np.bincount((ix*24+iy).ravel(), minlength=128*24).reshape(128, 24)
    mass = counts.sum(0)/counts.sum()
    assert np.min(mass) > 0 and np.min(counts.sum(1)) > 0
    cond = counts/counts.sum(1, keepdims=True)
    # Joint empirical histogram of future outcomes on the two replicas.
    ia, ib = iy[:, 0].reshape(n, 4), iy[:, 1].reshape(n, 4)
    op = np.zeros((24, 24))
    for j, a in enumerate([1, -1, -1, 1]):
        for k, b in enumerate([1, -1, -1, 1]):
            op += a*b*np.bincount(24*ia[:, j]+ib[:, k], minlength=576).reshape(24, 24)/(8*n)
    g = counts.T@cond/counts.sum()+13*(op+op.T)/2
    # Work in the centered subspace so negative eigenvalues are also handled.
    Q = np.linalg.qr(np.sqrt(mass)[:, None], mode="complete")[0][:, 1:]/np.sqrt(mass[:, None])
    _, rotations = np.linalg.eigh(Q.T@g@Q)
    pop = LAW.T@LAW/len(X)+13*cross(t)
    eig = np.linalg.eigvalsh(pop/np.sqrt(MASS[:, None]*MASS))
    result = []
    for k in (1, 2, 8):
        z = Q@rotations[:, -k:]
        zc = z-MASS@z
        white = zc@np.linalg.inv(np.linalg.cholesky(zc.T@(MASS[:, None]*zc))).T
        gap = eig[-k:].sum()-np.trace(white.T@pop@white)
        assert gap > -1e-7
        result.append(dict(method='table'+str(n), t=t, k=k, seed=seed, **metrics(
            white, cond@white, gap, (((cond-LAW)@white)**2).sum()/len(X))))
    return result


def write_csv(name, rows):
    path = ROOT/'results'/name
    path.parent.mkdir(exist_ok=True)
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator='\n')
        writer.writeheader()
        for row in rows:
            writer.writerow({k: format(x, '.10g') if isinstance(x, float) else x
                             for k, x in row.items()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--mode', choices=['mlp', 'table', 'both', 'profile', 'free', 'start'], default='both')
    args = parser.parse_args()
    with ProcessPoolExecutor(args.jobs) as pool:
        if args.mode == 'start':
            jobs = [(name, t, 1, seed, 800)
                    for name, t, seed in product(('start0', 'start1', 'constant'),
                                                 (.5, .8, .85, .88, 1.), range(5))]
            write_csv('finite_start.csv', list(pool.map(network, jobs)))
            return
        if args.mode == 'free':
            jobs = [('free', t, k, seed, 800)
                    for t, k, seed in product((.5, .8, .85, .88, 1.), (1, 2, 8), range(5))]
            write_csv('finite_free.csv', list(pool.map(network, jobs)))
            return
        if args.mode == 'profile':
            jobs = [('profile', t, k, seed, 800)
                    for t, k, seed in product((.5, .8, .85, .88, 1.), (1, 2, 8), range(5))]
            write_csv('finite_diagnostic.csv', list(pool.map(network, jobs)))
            return
        if args.mode != 'mlp':
            jobs = list(product(range(12), GRID, (1024, 8192)))
            write_csv('finite_table.csv', [r for rr in pool.map(empirical, jobs) for r in rr])
        if args.mode != 'table':
            methods = [('cross', t) for t in GRID]+[('predict', 0.), ('within', .5), ('paired', 1.)]
            jobs = [(name, t, k, seed, 800)
                    for (name, t), k, seed in product(methods, (1, 2, 8), range(5))]
            jobs += [('direct', 0., 1, seed, 800) for seed in range(5)]
            write_csv('finite_mlp.csv', list(pool.map(network, jobs)))


if __name__ == '__main__':
    main()
