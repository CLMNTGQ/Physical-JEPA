"""A two-stage joint-embedding predictor and recursive cross-pair memories."""
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
import torch
from torch import nn
from torch.nn import functional as F
from worlds import commands, families, DOMAINS

METHODS = ('matrix', 'add', 'learned', 'outer', 'noalign', 'trace')
NTRAIN, NDEV = 1536, 384
STEPS = 900


def tensor(x):
    return torch.as_tensor(x, dtype=torch.float32)


def project(history, future):
    """Fit context map and target encoder by reduced-rank ridge prediction.

    X is a same-pair history crossed with action indicators on TRAIN only.
    Future Y is centered separately by action. Solve the generalized
    eigenproblem for the two most predictable whitened sensor features.
    At inference only W, centering and the other-pair predictor are needed.
    """
    mu = future.mean(0)
    y = future-mu
    x = (history-history.mean(0))/history.std(0).clip(1e-6)
    cov = np.cov(y.reshape(-1, 16).T, bias=True)
    a = x.T@x/len(x)+.001*np.eye(x.shape[1])
    cross = np.einsum('nk,naj->akj', x, y)/len(y)
    gram = np.mean(cross.swapaxes(1, 2) @ np.linalg.solve(a[None], cross), 0)
    val, w = eigh(gram, cov+np.eye(16)*cov.trace()*1e-5)
    w = w[:, -2:][:, ::-1].copy()
    w *= np.sign(w[np.argmax(abs(w), 0), np.arange(2)])
    assert np.isfinite(w).all() and val[-2] > 0
    return mu, w, val[-2:][::-1].copy()


def standard(x):
    return x.mean(0), x.std(0).clip(1e-6)


def prepare(d):
    k = DOMAINS.index(d)
    h, _, f, other = families(d, NTRAIN, 79110+k, (3,))
    x, ref, y = h[3], other(), f()
    # Target-pair support exists only during training and is shared by all methods.
    mu, w, val = project(ref, y)
    center, sd = standard(x.reshape(-1, 32))
    u = commands(d)
    action = (u-u.mean(0))/u.std(0)
    raw = y-mu
    scale = np.sqrt(np.mean(raw**2))
    data = dict(x=(x-center)/sd, ref=(ref-center)/sd, y=raw@w, raw=raw/scale,
                action=action, center=center, sd=sd, mu=mu, w=w, val=val,
                scale=np.array([scale]))
    return data


def dense(in_dim, out_dim):
    return nn.Sequential(nn.Linear(in_dim, 64), nn.SiLU(), nn.Linear(64, 64),
                         nn.SiLU(), nn.Linear(64, out_dim))


def invert(m):
    a, b, c, d = m.unbind(-1)
    return torch.stack((d, -b, -c, a), -1)/(a*d-b*c).unsqueeze(-1)


def multiply(x, y):
    return (x.reshape(-1, 2, 2) @ y.reshape(-1, 2, 2)).reshape(-1, 4)


class Memory(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.encoder = dense(32, 4)
        self.predictor = dense(6, 16 if mode == 'trace' else 2)
        if mode in ('learned', 'trace'):
            self.mix = dense(12, 4)
            nn.init.zeros_(self.mix[-1].weight)
            nn.init.zeros_(self.mix[-1].bias)
        self.register_buffer('eye', torch.tensor([1., 0., 0., 1.]))

    def encode(self, x):
        v = self.encoder(x)
        if self.mode not in ('matrix', 'noalign'):
            return v
        # A rotation times an upper triangular factor with positive diagonal.
        # Stable invertibility even before the memory has learned anything.
        theta, a, b, d = v.unbind(-1)
        c, s = torch.cos(theta), torch.sin(theta)
        r, u = torch.exp(torch.tanh(a)), torch.exp(torch.tanh(d))
        b = torch.tanh(b)
        return torch.stack((c*r, c*b-s*u, s*r, s*b+c*u), -1)

    def compose(self, h):
        if self.mode == 'outer':
            return h[:, 0]+h[:, -1]
        q = h[:, 0]
        for j in range(1, h.size(1), 2):
            b, c = h[:, j], h[:, j+1]
            if self.mode in ('matrix', 'noalign'):
                q = multiply(c, multiply(invert(b), q))
            elif self.mode in ('learned', 'trace'):
                q = q-b+c+self.mix(torch.cat((q,b,c), -1))
            else:
                q = q-b+c
        return q

    def forecast(self, q, action):
        m, k = len(q), len(action)
        if self.mode in ('matrix', 'noalign'):
            q = q-self.eye
        return self.predictor(torch.cat((q[:, None].expand(m, k, 4),
                                         action[None].expand(m, k, 2)), -1))


def train(job):
    folder, d, method, seed = job
    torch.set_num_threads(1)
    torch.manual_seed(83000+seed)
    with np.load(folder/f'{d}-train.npz', allow_pickle=False) as raw:
        x, ref, y, action = [tensor(raw[k]) for k in
                             ('x', 'ref', 'raw' if method == 'trace' else 'y', 'action')]
    model = Memory(method)
    opt = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.0001)
    rng = np.random.default_rng(84000+seed)
    for it in range(STEPS):
        if it in (600, 800):
            opt.param_groups[0]['lr'] *= .3
        idx = rng.integers(len(x), size=64)
        h = model.encode(torch.cat((x[idx], ref[idx, None]), 1))
        q, direct = model.compose(h[:, :3]), h[:, 3]
        pred = model.forecast(torch.cat((q, direct)), action)
        a, b = pred.chunk(2)
        loss = F.mse_loss(a, y[idx])+F.mse_loss(b, y[idx])
        if method != 'noalign':
            loss = loss+.25*F.mse_loss(q, direct.detach())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
    assert torch.isfinite(loss)
    torch.save(model.state_dict(), folder/f'{d}-{method}-{seed}.pt')
    return d, method, seed, float(loss.detach())


@torch.no_grad()
def inference(folder, d, method, seed, h, data):
    model = Memory(method)
    model.load_state_dict(torch.load(folder/f'{d}-{method}-{seed}.pt', weights_only=True,
                                     map_location='cpu'))
    model.eval()
    x = tensor((h-data['center'])/data['sd'])
    q = model.compose(model.encode(x))
    f = model.forecast(q, tensor(data['action'])).double().numpy()
    if method == 'trace':
        f = (f*data['scale'])@data['w']
    assert np.isfinite(f).all()
    return f, sum(v.numel() for v in model.parameters())
