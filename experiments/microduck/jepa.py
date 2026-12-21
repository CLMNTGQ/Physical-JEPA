"""Action-conditioned JEPA core; no target observations in forward()."""
import copy
import torch
from torch import nn
from torch.nn import functional as F


class JEPA(nn.Module):
    def __init__(self, channels=20, width=16, hidden=64):
        super().__init__()
        self.online = nn.Sequential(nn.Linear(channels, hidden), nn.SiLU(),
                                    nn.Linear(hidden, width))
        self.target = copy.deepcopy(self.online).requires_grad_(False)
        self.record = nn.GRU(width, hidden, batch_first=True)
        self.path = nn.GRU(hidden + 3, hidden, batch_first=True)
        self.predictor = nn.Sequential(nn.Linear(hidden + 4, hidden),
                                       nn.SiLU(), nn.Linear(hidden, width))

    def forward(self, history, source_actions, actions, horizons):
        # history: B,P,R,T,C; source_actions: B,P,R,3
        b,p,r,t,c = history.shape
        z = self.online(history).reshape(b*p*r,t,-1)
        rec = self.record(z)[1][0].reshape(b*p,r,-1)
        paths = self.path(torch.cat((rec,source_actions.reshape(b*p,r,3)), -1))[1][0]
        context = paths.reshape(b,p,-1).mean(1)
        # actions: B,A,3; horizons: B,A,1 (normalized)
        return self.predictor(torch.cat((context[:,None].expand(-1,actions.shape[1],-1),
                                         actions,horizons),-1))

    @torch.no_grad()
    def encode_target(self, future):
        # future: B,A,C; endpoint sensor observation at requested horizon
        return self.target(future)

    @torch.no_grad()
    def update_target(self, tau=0.99):
        if not 0 <= tau < 1:
            raise ValueError("tau must be in [0,1)")
        for target, online in zip(self.target.parameters(),self.online.parameters()):
            target.mul_(tau).add_(online,alpha=1-tau)


def regularize(z):
    z = z.reshape(-1,z.shape[-1])
    if len(z)<2:
        raise ValueError("need at least two observations")
    centered = z-z.mean(0)
    cov = centered.T @ centered / (len(z)-1)
    var = F.relu(1-(cov.diag()+1e-4).sqrt()).mean()
    off = cov-torch.diag_embed(cov.diag())
    return var, off.square().sum()/z.shape[-1]


def objective(model, history, source_actions, actions, horizons, future,
              pair_weight=0.0):
    pred = model(history,source_actions,actions,horizons)
    target = model.encode_target(future)
    latent = F.mse_loss(pred,target)
    var,cov = regularize(model.online(history))
    pv,pc = regularize(pred)
    pair = pred.new_zeros(())
    if pair_weight:
        # Training batches must contain adjacent matched A/B worlds.
        if len(pred)%2:
            raise ValueError("paired batch required")
        pair = F.mse_loss(pred[::2]-pred[1::2],target[::2]-target[1::2])
    loss = latent + 0.1*(var+pv) + 0.01*(cov+pc) + pair_weight*pair
    return loss, dict(latent=latent,variance=var+pv,covariance=cov+pc,paired=pair)
