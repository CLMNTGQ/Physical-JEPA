"""Group generation. Test support and outcomes are separate functions."""
from dataclasses import dataclass

import numpy as np
from mechanics import PLANS, simulate

SEEDS = dict(train=31415, read=27182, dev=16180, test=14142)
UNSEEN = dict(grasp=(2.45, 2.95, 3.55), walk=(.43, .52, .61))


@dataclass
class Support:
    # features: group, replica, context, plan, input. Ends with T,S1,S2,command.
    features: np.ndarray
    trace: np.ndarray


def index(domain, split):
    return SEEDS[split]+(100000 if domain == 'walk' else 0)


def design(domain, split, n):
    """Three source values iid on [-1,1]. Two independent reference completions."""
    rng = np.random.default_rng(index(domain, split))
    x = rng.uniform(-1, 1, (n, 4))
    # (10,01,00) and (10,01,00'). Same two outer paths and zero-state sensor cue.
    phys = np.stack([x[:, [0, 1, 2]], x[:, [0, 1, 3]]], axis=1)
    # Construct explicit, positive finger and object compliances for each world.
    a, b, d = (1+.27*phys).transpose(2, 0, 1)
    finger0 = (np.maximum(0, d-a)+np.minimum(d, b))/2
    finger1, obj0, obj1 = a-d+finger0, d-finger0, b-finger0
    assert min(finger0.min(), finger1.min(), obj0.min(), obj1.min()) > 0
    assert np.allclose(finger1+obj1, 1+.27*(phys[:, :, 0]+phys[:, :, 1]-phys[:, :, 2]))
    # Marker order T, reference marker, outer marker.
    a = rng.choice([-1., 1.], (n, 2, 3))
    b = np.where(rng.random(a.shape) < .5, a, rng.choice([-1., 1.], a.shape))
    u = np.stack([a, b], 1)
    u[:, :, 1, [0, 2]] = u[:, :, 0, [0, 2]]
    return phys, u


def support(domain, split, n):
    phys, u = design(domain, split, n)
    # Simulate each unique source once. The actor never receives the generating factors.
    x = np.concatenate([phys[:, 0], phys[:, 1, 2:]], axis=1)
    tr = simulate(domain, x)[0]
    source = np.stack([tr[:, :3], tr[:, [0, 1, 3]]], 1)
    assert np.array_equal(source[:, 0, :2], source[:, 1, :2])
    flat = np.broadcast_to(source.reshape(n, 1, 2, -1), (n, 2, 2, 216))
    feats = np.concatenate([flat, u], -1)
    xs = np.repeat(feats[:, :, :, None], 2, axis=3)
    plan = np.broadcast_to(np.array([-1., 1.])[None, None, None, :, None], xs.shape[:-1]+(1,))
    return Support(np.concatenate([xs, plan], -1).astype('float32'), source)


def new_menu(features, domain):
    a, b = PLANS[domain]
    x = np.repeat(features[..., :1, :], 3, axis=3)
    x[..., -1] = 2*(np.array(UNSEEN[domain])-a)/(b-a)-1
    return x


def outcomes(domain, split, n, new=False):
    phys, u = design(domain, split, n)
    q = phys[:, :, 0]+phys[:, :, 1]-phys[:, :, 2]
    plans = UNSEEN[domain] if new else PLANS[domain]
    tr, cost, peak = simulate(domain, q, plans)
    out = np.broadcast_to(tr.reshape(n, 1, 2, len(plans), 36), (n, 2, 2, len(plans), 36))
    rng = np.random.default_rng(index(domain, split)+600000)
    mu = np.repeat(u[:, :, :, None, :], len(plans), axis=3)
    mu[..., 0] *= np.where(np.array(plans) <= np.mean(PLANS[domain]), -1., 1.)
    nuisance = mu*np.where(rng.random(mu.shape) < .95, 1., -1.)
    obs = np.concatenate([out, nuisance], -1).astype('float32')
    return obs, cost, peak


def observer(domain, trace):
    """Known-model observer. Infer the effective coordinates from standard support trials."""
    if domain == 'grasp':
        normal = trace[..., 0, -1, 2]*4
        recovered = (PLANS[domain][0]/normal-1)/.27
    else:
        # First sample of height is monotonic on the support domain.
        grid = np.linspace(-1., 1., 1001)
        height = simulate(domain, grid, plans=(PLANS[domain][0],))[0][:, 0, 0, 1]
        assert np.all(np.diff(height) < 0)
        recovered = np.interp(trace[..., 0, 0, 1], height[::-1], grid[::-1])
    q = recovered[..., 0]+recovered[..., 1]-recovered[..., 2]
    return np.repeat(simulate(domain, np.clip(q, -3, 3))[1][:, None], 2, axis=1)


if __name__ == '__main__':
    for domain in PLANS:
        n = 128
        x = support(domain, 'dev', n)
        pred = observer(domain, x.trace)
        y, c, _ = outcomes(domain, 'dev', n)
        print(domain, x.features.shape, y.shape, "known-model error", abs(c-pred[:, 0]).max(),
              "A share", (c.argmin(2) == 0).mean(),
              "reversals", (c.argmin(2)[:, 0] != c.argmin(2)[:, 1]).sum(),
              "random regret", abs(c[..., 0]-c[..., 1]).mean()/2)
