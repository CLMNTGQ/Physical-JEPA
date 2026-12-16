"""Decoder control shared by archived and fresh JEPA fits."""
from itertools import product
from pathlib import Path
import numpy as np
import torch
from scipy.spatial.distance import cdist

from learn import mlp, standard
from width_train import inputs, predictor, width

HEADS = ('linear', 'quadratic', 'rbf')


class Head:
    """One ridge readout. The only input is the predicted latent of one plan."""
    def __init__(self, x, y, kind, scale=1., penalty=.001):
        self.kind, self.scale, self.penalty = kind, scale, penalty
        v = x.reshape(-1, x.shape[-1]).astype(float)
        self.center, self.sd = v.mean(0), v.std(0).clip(1e-5)
        self.k = v.shape[1]
        if kind == 'rbf':
            inds = np.random.default_rng(430).choice(len(v), 96, replace=False)
            self.points = (v[inds]-self.center)/self.sd
        u = self.lift(v)
        self.m, self.s = u.mean(0), u.std(0).clip(1e-5)
        u = (u-self.m)/self.s
        target = np.broadcast_to(y[:, None], x.shape[:-1]).flatten()
        self.mean = target.mean()
        A = u.T@u/len(u)+penalty*np.eye(u.shape[1])
        self.weight = np.linalg.solve(A, u.T@(target-self.mean)/len(u))/self.s
        self.bias = self.mean-self.m@self.weight

    def lift(self, v):
        if self.kind == 'linear':
            return v
        if self.kind == 'quadratic':
            i, j = np.triu_indices(self.k)
            return np.column_stack((v, v[:, i]*v[:, j]))
        if self.kind != 'rbf':
            raise ValueError(self.kind)
        z = (v-self.center)/self.sd
        return np.exp(-cdist(z, self.points, 'sqeuclidean')/(2*self.scale**2*self.k))

    def __call__(self, x):
        u = self.lift(x.reshape(-1, self.k).astype(float))
        return (u@self.weight+self.bias).reshape(x.shape[:-1])


def costs(values, y):
    """Regret in each record. Rows in the same group are dependent."""
    assert np.isfinite(values).all()
    ix = values.argmin(-1)
    return np.take_along_axis(y[:, None], ix[..., None], axis=-1)[..., 0]-y.min(-1)[:, None]


def choose(kind, x, y, dev, c):
    grid = product((.5, 1.5), (.0001, .01)) if kind == 'rbf' else [(1., .001)]
    heads = [Head(x, y, kind, a, b) for a, b in grid]
    return min(heads, key=lambda h: costs(h(dev), c).mean())


class Checkpoint:
    def __init__(self, folder, domain, tag, seed):
        old = tag == 'archive'
        suffix = 'cross' if old else tag
        ck = torch.load(folder/f'{domain}-{suffix}-{seed}.pt', weights_only=True, map_location='cpu')
        self.tag = 'k1' if old else tag
        self.k = width(self.tag)
        self.p = predictor(self.tag)
        self.p.load_state_dict(ck['model' if old else 'base'])
        self.p.eval()
        self.e = mlp(39, self.k)
        self.e.load_state_dict(ck['target' if old else 'encoder'])
        self.e.eval()
        self.ref = None
        self.budget = {}
        if old:
            self.xn = ck['center'], ck['scale']
            with np.load(folder/f'{domain}.npz') as raw:
                self.yn = standard(torch.as_tensor(raw['obs']), .03)
            self.transform = ck['latent_mu'], ck['latent_sd'], torch.eye(1)
        else:
            self.xn, self.yn, self.transform = ck['xn'], ck['yn'], ck['transform']
            self.ref = predictor(self.tag)
            self.ref.load_state_dict(ck['refined'])
            self.ref.eval()
            self.budget = {k: ck[k] for k in ('train_params', 'deploy_params', 'target_rank', 'pred_rank')}

    @torch.no_grad()
    def deploy(self, x):
        u = inputs(x, self.xn, self.tag)
        base = self.p(u).numpy().astype(float)
        refined = self.ref(u).numpy().astype(float) if self.ref else None
        return base, refined

    @torch.no_grad()
    def exact(self, x, obs):
        """Post-decision intervention. Integrate the eight marker outcomes."""
        a, b = self.yn
        trace = (torch.tensor(obs[..., :36])-a[:36])/b[:36]
        signs = torch.tensor(x[..., -4:-1])
        signs[..., 0] *= torch.tensor(x[..., -1])
        result = np.zeros((*x.shape[:-1], self.k), dtype=np.float64)
        mu, sd, T = self.transform
        for e in product((-1., 1.), repeat=3):
            cue = (signs*torch.tensor(e)-a[-3:])/b[-3:]
            if self.tag == 'mask8':
                cue.zero_()
            y = torch.cat((trace, cue), dim=-1)
            raw = self.e(y)
            exact = ((raw-mu)/sd)@T
            mass = np.prod([.95 if sign == 1 else .05 for sign in e])
            result += mass*exact.numpy().astype(float)
        assert np.isfinite(result).all()
        return result


def groupstats(delta, repeat=10000, seed=70802):
    """Crossed resampling of paired fits and independent data groups."""
    rng = np.random.default_rng(seed)
    nseed, n = delta.shape
    samples = []
    for _ in range(repeat//100):
        z = rng.integers(0, nseed, (100, nseed))
        g = rng.integers(0, n, (100, n))
        samples.append(np.take_along_axis(delta[z].mean(1), g, axis=1).mean(1))
    a, b, c, d = np.quantile(np.concatenate(samples), [.00625, .025, .975, .99375])
    means = delta.mean(0)
    keep = np.argsort(abs(means))[:-max(1, int(np.ceil(.01*n)))]
    return dict(effect=means.mean(), low95=b, high95=c, low9875=a, high9875=d,
                trimmed=means[keep].mean(), positive=int((delta.mean(1) > 0).sum()))
