"""Small action-conditioned models. No interaction with the missing pair at inference."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from learn import mlp, standard
from width_train import whiten, rank
from transfer_worlds import plans, objectives

SYSTEMS = ('push', 'spring', 'pixels')
K = 8
SIDE = 24


def camera(traces):
    """Fixed smooth camera with distance compression and an orientation mark."""
    frames = traces.reshape(-1, 4)
    images = np.empty((len(frames), SIDE, SIDE), np.float32)
    yy, xx = np.mgrid[:SIDE, :SIDE].astype(np.float32)
    for begin in range(0, len(frames), 1000):
        pos = frames[begin:begin+1000, :, None, None]
        x = xx-6.-8.8*np.arctan(2*pos[:, 0])
        y = yy-11.5+6.1*np.arctan(2*pos[:, 1])
        theta = 3*pos[:, 2]
        disk = np.clip(3.65-np.sqrt(x*x+y*y), 0., 1.)
        dot = np.exp(-((x-1.9*np.cos(theta))**2+(y+1.9*np.sin(theta))**2)/1.25)
        images[begin:begin+len(pos)] = .62*disk+.38*dot
    return images.reshape(*traces.shape[:-1], SIDE, SIDE)


def domain(system):
    return 'push' if system == 'pixels' else system


def input_data(folder, system, split):
    x = np.load(folder/f'{domain(system)}-{split}-input.npy', allow_pickle=False)
    if system == 'pixels':
        return torch.tensor(camera(x[..., [1, 4, 7], :]).reshape(len(x), 2, 18, SIDE, SIDE))
    return torch.tensor(x.reshape(len(x), 2, -1))


def output_data(folder, system, split):
    with np.load(folder/f'{domain(system)}-{split}-out.npz') as data:
        raw = data['trace']
    if system == 'pixels':
        return torch.tensor(camera(raw[..., -1, :]).reshape(len(raw), 8, SIDE, SIDE))
    return torch.tensor(raw.reshape(len(raw), 8, -1))


def actions(system):
    a = torch.tensor(plans(domain(system)), dtype=torch.float32)
    return (a-a.mean(0))/a.std(0, unbiased=False)


def pixel_encoder():
    # A shared patch projection and an image-level MLP. One embedding per frame.
    return nn.Sequential(nn.Conv2d(1, 8, 4, stride=4), nn.GELU(), nn.Flatten(),
                         nn.Linear(288, 48), nn.BatchNorm1d(48), nn.GELU(), nn.Linear(48, K))


def gaussian_penalty(z):
    """Characteristic function discrepancy on 32 projected directions, 17 nodes."""
    axis = F.normalize(torch.randn(z.shape[1], 32), dim=0)
    grid = torch.linspace(0., 3., 17)
    phi = torch.exp(-.5*grid.square())
    phase = (z@axis)[..., None]*grid
    # Symmetric integration over [-3,3] via trapezoids on [0,3].
    err = (phase.cos().mean(0)-phi).square()+phase.sin().mean(0).square()
    return 2*len(z)*torch.trapezoid(err*phi, grid, dim=-1).mean()


def arch(system):
    pixels = system == 'pixels'
    return (mlp(18*K+3 if pixels else 195, K), pixel_encoder() if pixels else mlp(32, K))


@torch.no_grad()
def encode_images(encoder, x):
    frames = x.reshape(-1, 1, SIDE, SIDE)
    return torch.cat([encoder(chunk) for chunk in frames.split(1024)]).reshape(*x.shape[:-2], K)


def joined(x, menu):
    return torch.cat((x[:, :, None].expand(-1, -1, 8, -1),
                      menu[None, None].expand(len(x), 2, -1, -1)), -1)


def sampled(rng, n):
    return rng.choice(n, 64, replace=False), rng.integers(2, size=64), rng.integers(8, size=64)


def base_train(system, x, y, seed):
    torch.manual_seed(33000+seed)
    rng = np.random.default_rng(43000+seed)
    pixels = system == 'pixels'
    p, e = arch(system)
    a = actions(system)
    state = dict(system=system)
    if not pixels:
        xc, xs = standard(x, .03)
        yc, ys = standard(y, .03)
        x, y = (x-xc)/xs, (y-yc)/ys
        state.update(xc=xc, xs=xs, yc=yc, ys=ys)
    param = list(p.parameters())+list(e.parameters())
    opt = torch.optim.AdamW(param, lr=.002, weight_decay=.001)
    for it in range(400):
        if it == 320:
            opt.param_groups[0]['lr'] = .0005
        i, b, j = sampled(rng, len(x))
        if pixels:
            frames = torch.cat((x[i, b], y[i, j][:, None]), 1)
            embeds = e(frames.reshape(-1, 1, SIDE, SIDE)).reshape(len(i), 19, K)
            history, z = embeds[:, :-1].flatten(1), embeds[:, -1]
            reg = .09*gaussian_penalty(z)
        else:
            history = x[i, b]
            z, _ = whiten(e(y[i, j]))
            reg = 0.
        loss = F.mse_loss(p(torch.cat((history, a[j]), -1)), z)+reg
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(param, 1.)
        opt.step()
    assert torch.isfinite(loss)
    e.eval().requires_grad_(False)
    if pixels:
        u = encode_images(e, x).flatten(-2)
        z = encode_images(e, y)
    else:
        u = x
        z, trans = whiten(e(y))
        state.update(transform=trans)
    state.update(encoder=e.state_dict(), base={k: v.clone() for k, v in p.state_dict().items()},
                 train_params=sum(v.numel() for v in param),
                 active_params=sum(v.numel() for v in p.parameters())+
                 (sum(v.numel() for v in e.parameters()) if pixels else 0),
                 target_rank=rank(z), target_var=float(z.var(dim=(0, 1), unbiased=False).mean()))
    before = {k: v.clone() for k, v in e.state_dict().items()}
    opt = torch.optim.AdamW(p.parameters(), lr=.001, weight_decay=.001)
    for it in range(200):
        if it == 160:
            opt.param_groups[0]['lr'] = .00025
        i, b, j = sampled(rng, len(u))
        out = p(torch.cat((u[i, b], a[j]), -1))
        loss = F.mse_loss(out, z[i, j])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    assert all(torch.equal(v, before[k]) for k, v in e.state_dict().items())
    assert torch.isfinite(loss)
    state.update(updated=p.state_dict())
    return state


def control_train(system, mode, x, target, seed):
    torch.manual_seed(33000+seed)
    rng = np.random.default_rng(43000+seed)
    xc, xs = standard(x, .03)
    yc, ys = standard(target, .0001)
    x = (x-xc)/xs
    y = (target-yc)/ys
    p = mlp(x.shape[-1]+3, y.shape[-1])
    opt = torch.optim.AdamW(p.parameters(), lr=.002, weight_decay=.001)
    a = actions(system)
    for it in range(400):
        if it == 320:
            opt.param_groups[0]['lr'] = .0005
        i, b, j = sampled(rng, len(x))
        loss = F.mse_loss(p(torch.cat((x[i, b], a[j]), -1)), y[i, j])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(p.parameters(), 1.)
        opt.step()
    return dict(model=p.state_dict(), xc=xc, xs=xs, yc=yc, ys=ys, mode=mode,
                params=sum(v.numel() for v in p.parameters()))


def train(job):
    path, system, seed = job
    torch.set_num_threads(1)
    x = input_data(path, system, 'train')
    y = output_data(path, system, 'train')
    state = base_train(system, x, y, seed)
    if system != 'pixels':
        state['trace'] = control_train(system, 'trace', x, y, seed)
        # Expose cost labels only after fitting both predictive representations.
        read = input_data(path, system, 'read')
        with np.load(path/f'{system}-read-out.npz') as data:
            c = objectives(system, data['trace'], data['peak'])
        labels = torch.tensor(c.reshape(len(read), 8, 3), dtype=torch.float32)
        state['direct'] = control_train(system, 'direct', read, labels, seed)
    file = path/f'{system}-{seed}.pt'
    torch.save(state, file)
    return file.name, state['target_rank']


@torch.no_grad()
def forward(state, x):
    system = state['system']
    p, e = arch(system)
    e.load_state_dict(state['encoder'])
    p.eval()
    e.eval()
    if system == 'pixels':
        u = encode_images(e, x).flatten(-2)
    else:
        u = (x-state['xc'])/state['xs']
    h = joined(u, actions(system))
    predictions = {}
    for key in ('base', 'updated'):
        p.load_state_dict(state[key])
        predictions[key] = p(h).double().numpy().reshape(len(x), 2, 2, 4, K)
    if system != 'pixels':
        for mode, count in [('trace', 32), ('direct', 3)]:
            control = state[mode]
            pred = mlp(195, count).eval()
            pred.load_state_dict(control['model'])
            norm = (x-control['xc'])/control['xs']
            target = pred(joined(norm, actions(system)))*control['ys']+control['yc']
            predictions[mode] = target.double().numpy().reshape(len(x), 2, 2, 4, count)
    return predictions


@torch.no_grad()
def encode_outcomes(state, y):
    _, e = arch(state['system'])
    e.load_state_dict(state['encoder'])
    e.eval()
    if state['system'] == 'pixels':
        z = encode_images(e, y)
    else:
        m, s, t = state['transform']
        z = ((e((y-state['yc'])/state['ys'])-m)/s)@t
    return z.double().numpy().reshape(len(y), 2, 4, K)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--stop', type=int, default=6)
    args = parser.parse_args()
    torch.set_num_threads(1)
    jobs = product([args.cache], SYSTEMS, range(args.start, args.stop))
    with ProcessPoolExecutor(args.jobs) as pool:
        for i, done in enumerate(pool.map(train, jobs)):
            print(i+1, *done, flush=True)
