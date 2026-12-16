"""Small sensor-window comparisons. All learned feature targets are trained jointly."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as fn

METHODS = ('cross', 'predict', 'paired', 'average', 'within', 'inverse', 'fork',
           'align_inv', 'fork_align_inv', 'clean', 'pool', 'direct', 'pool_direct',
           'gap', 'trace', 'end', 'no00', 'no10', 'no01', 'direct_no00', 'labels128')
NSEED = 5
NSTEP = 400
NTRAIN = 512
NREAD = 128
NDEV = 128


def mlp(dim, out):
    return nn.Sequential(nn.Linear(dim, 48), nn.Tanh(), nn.Linear(48, 48),
                         nn.Tanh(), nn.Linear(48, out))


class Pooled(nn.Module):
    """Attention over tagged records instead of flattening in a fixed role order."""
    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(75, 48), nn.Tanh(), nn.Linear(48, 48))
        self.weights = nn.Linear(48, 1)
        self.head = mlp(52, 1)
        self.register_buffer("roles", torch.eye(3))

    def forward(self, x):
        rows = x[..., :216].reshape(-1, 3, 72)
        tags = self.roles.unsqueeze(0).expand(len(rows), -1, -1)
        e = self.encode(torch.cat([rows, tags], -1))
        state = (e*self.weights(e).softmax(1)).sum(1)
        return self.head(torch.cat([state, x[..., -4:].reshape(-1, 4)], 1)).reshape(*x.shape[:-1], 1)


def preprocess(x, method, center, scale):
    x = (torch.as_tensor(x)-center)/scale
    if method in ('no00', 'no10', 'no01', 'direct_no00'):
        i = {'no00': 2, 'direct_no00': 2, 'no10': 0, 'no01': 1}[method]
        x[..., i*72:(i+1)*72] = 0
        if i in (1, 2):
            x[..., -i-1] = 0  # no00 removes S1, no01 removes S2
    if method == 'clean':
        x[..., -4:-1] = 0
    if method == 'end':
        x[..., :216].view(*x.shape[:-1], 6, 12, 3)[..., :-1, :] = 0
    return x


def latent_loss(p, z, method, inverse):
    """Dimensions are group, replica, record, plan, scalar. Controls are adaptations."""
    loss = fn.mse_loss(p, z)
    dp = (p[..., 0, :]-p[..., 1, :])/2
    dz = (z[..., 0, :]-z[..., 1, :])/2
    h, d = dp[:, :, 0]-dp[:, :, 1], dz[:, :, 0]-dz[:, :, 1]
    if method in ('cross', 'clean', 'pool', 'end', 'no00', 'no10', 'no01'):
        loss = loss-6.5*(d[:, 0]*d[:, 1]).mean()
    elif method == 'paired':
        loss = loss+6.5*(h*h-2*h*d).mean()
    elif method == 'within':
        loss = loss-13*(dz[:, 0]*dz[:, 1]).mean()
    elif method == 'average':
        loss = loss-6.5*d.mean(1).square().mean()
    if method in ('fork', 'fork_align_inv'):
        loss = loss+fn.mse_loss(2*dp, 2*dz)
    if method in ('inverse', 'align_inv', 'fork_align_inv'):
        # The starting state is constant. Distinguish the two commands
        # from their encoded outcomes with a training-only action head.
        labels = torch.tensor([-1., 1.]).view(1, 1, 1, 2, 1)
        loss = loss+fn.mse_loss(inverse(z), labels.expand_as(z))
    if method in ('align_inv', 'fork_align_inv'):
        loss = loss+fn.mse_loss(z[:, 0], z[:, 1])+fn.mse_loss(p[:, 0], p[:, 1])
    return loss


def ridge(x, y):
    x = x.astype(float).reshape(-1, x.shape[-1])
    y = np.broadcast_to(y[:, None], (len(y), 2)+y.shape[1:]).reshape(-1)
    a, b = x.mean(0), y.mean()
    scale = np.maximum(1e-5, x.std(0))
    u = (x-a)/scale
    w = np.linalg.solve(u.T@u/len(u)+.001*np.eye(u.shape[1]), u.T@(y-b)/len(u))/scale
    return w, b-a@w


def standard(x, floor):
    x = x.reshape(-1, x.shape[-1])
    return x.mean(0), x.std(0, unbiased=False).clamp(min=floor)


def fit(train_x, train_o, train_cost, method, seed):
    torch.manual_seed(500+seed)
    x0 = torch.as_tensor(train_x)
    xc, xs = standard(x0, .03)
    x = preprocess(x0, method, xc, xs)
    y0 = torch.as_tensor(train_o)
    yc, ys = standard(y0, .03)
    y = (y0-yc)/ys
    if method == 'clean':
        y[..., -3:] = 0
    costs = torch.tensor(train_cost[:, None, :, :, None], dtype=torch.float32)
    cc, cs = float(costs.mean()), float(costs.std(unbiased=False))
    cost = ((costs-cc)/cs).expand(-1, 2, -1, -1, -1)
    dim = 36 if method == 'trace' else 1
    model = Pooled() if method in ('pool', 'pool_direct') else mlp(220, dim)
    target = mlp(39, 1)
    inverse = nn.Linear(1, 1)
    direct = method in ('direct', 'pool_direct', 'direct_no00', 'trace', 'gap', 'labels128')
    active = [model] if direct else [model, target]
    if method in ('align_inv', 'fork_align_inv', 'inverse'):
        active.append(inverse)
    params = [p for module in active for p in module.parameters()]
    opt = torch.optim.Adam(params, lr=.002)
    rng = np.random.default_rng(seed+907)
    for step in range(NSTEP):
        if step == 320:
            opt.param_groups[0]['lr'] = .0005
        ii = rng.choice(len(x), 64, replace=False)
        pred = model(x[ii])
        if method == 'trace':
            loss = fn.mse_loss(pred, y[ii, ..., :36])
        elif method == 'gap':
            loss = fn.mse_loss(pred.diff(dim=3), cost[ii].diff(dim=3))
        elif direct:
            loss = fn.mse_loss(pred, cost[ii])
        else:
            raw = target(y[ii])
            z = (raw-raw.mean())/raw.std(unbiased=False).clamp(min=1e-6)
            loss = latent_loss(pred, z, method, inverse)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    assert torch.isfinite(loss)
    model.eval()
    target.eval()
    state = dict(center=xc, scale=xs, mu=cc, sigma=cs, ym=yc[:36], ys=ys[:36])
    if not direct:
        with torch.no_grad():
            raw = target(y)
            state.update(target=target.state_dict(), latent_mu=raw.mean(),
                         latent_sd=raw.std(unbiased=False).clamp(min=1e-6))
    return model, state, int(sum(p.numel() for p in params)), int(sum(p.numel() for p in model.parameters()))


def features(model, state, x, method):
    with torch.no_grad():
        return model(preprocess(x, method, state['center'], state['scale'])).numpy().astype(float)


def cost_forecast(feat, state, method, domain, head):
    if method in ('direct', 'direct_no00', 'pool_direct', 'gap'):
        return state['mu']+feat[..., 0]*state['sigma']
    if method == 'trace':
        raw = feat*state['ys'].numpy()+state['ym'].numpy()
        penalty = .09*raw[..., -1]**2 if domain == 'grasp' else .04*(raw[..., 2::3]**2).mean(-1)
        return (raw[..., -3]-1)**2+penalty
    return feat@head[0]+head[1]
