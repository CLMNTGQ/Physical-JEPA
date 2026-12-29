"""Small action-conditioned learners for the oscillator development panel."""
from copy import deepcopy

import numpy as np
import torch
from torch import nn

from panels import ACTIONS

SEEDS=(1501,1502,1503)
NAMES=('direct','gru','direct_all','jepa','persistent','interventions','scales','combined')
EXTRA=('direct_both','direct_action','direct_support','jepa_action','jepa_support')
SCALE=20.
DECAY=.99


def two_scales(x):
    blocks=x.unflatten(-1,(5,5))
    mean=blocks.mean(-1,keepdim=True)
    return torch.cat((mean.squeeze(-1),(blocks[...,:4]-mean).flatten(-2)),dim=-1)


class Encoder(nn.Module):
    def __init__(self,scales=False,recurrent=False):
        super().__init__()
        self.scales=scales
        self.recurrent=recurrent
        self.net=(nn.GRU(1,32,batch_first=True) if recurrent else
                  nn.Sequential(nn.Linear(25,64),nn.SiLU(),nn.Linear(64,32)))

    def forward(self,x):
        if self.recurrent:
            _,h=self.net(x.reshape(-1,25,1).contiguous())
            return h.reshape(*x.shape[:-1],32)
        return self.net(two_scales(x) if self.scales else x)


def action_errors(residual,commands=True,supports=True):
    # family x support x action x coordinate
    i,j=torch.triu_indices(3,3,offset=1)
    action=residual[:,:,i]-residual[:,:,j]
    surface=residual[:,0]-residual[:,1]
    return commands*action.square().mean()+supports*surface.square().mean()


class Model(nn.Module):
    def __init__(self,name):
        super().__init__()
        if name not in NAMES+EXTRA:
            raise ValueError(name)
        self.latent=not name.startswith('direct') and name!='gru'
        self.persistent=name in ('persistent','combined','direct_all')
        both=name in ('interventions','combined','direct_all','direct_both')
        self.commands=both or name.endswith('_action')
        self.supports=both or name.endswith('_support')
        self.encoder=Encoder(name in ('scales','combined','direct_all'),name=='gru')
        self.predictor=nn.Sequential(nn.Linear(129,96),nn.SiLU(),nn.Linear(96,96),nn.SiLU(),
                                     nn.Linear(96,32 if self.latent else 25))
        self.register_buffer('speeds',torch.tensor((ACTIONS-.42)/.18,dtype=torch.float32))
        if self.latent:
            self.teacher=deepcopy(self.encoder).requires_grad_(False)

    def forward(self,source):
        if source.shape[1:]!=(3,2,25):
            raise ValueError('Expected three roles, two trials, 25 readings')
        z=self.encoder(source)
        regularizer=z.new_zeros(())
        if self.latent:
            sd=(z.flatten(0,-2).var(0,unbiased=False)+1e-4).sqrt()
            regularizer=.1*torch.relu(.5-sd).mean()
        if self.persistent:
            fixed,dynamic=z.split(16,-1)
            regularizer=regularizer+.1*(fixed[:,:,0]-fixed[:,:,1]).square().mean()
            z=torch.cat((fixed.mean(-2,keepdim=True).expand_as(fixed),dynamic),-1)
        z=z.flatten(-2)
        # Shared encoder and no attention between alternatives. The second material
        # cannot change a forecast for the first, even through batch normalization.
        context=torch.cat((z[:,:1].expand(-1,2,-1),z[:,1:]),-1)
        inputs=torch.cat((context.unsqueeze(-2).expand(-1,-1,3,-1),
                          self.speeds.view(1,1,3,1).expand(len(z),2,-1,-1)),-1)
        return self.predictor(inputs),regularizer

    def objective(self,source,future):
        pred,reg=self(source)
        target=self.teacher(future).detach() if self.latent else future
        residual=pred-target
        loss=residual.square().mean()
        if self.commands or self.supports:
            loss=loss+action_errors(residual,self.commands,self.supports)
        return loss+reg

    @torch.no_grad()
    def update_teacher(self):
        if self.latent:
            for t,e in zip(self.teacher.parameters(),self.encoder.parameters(),strict=True):
                t.mul_(DECAY).add_(e,alpha=1-DECAY)


def scaled(x):
    return torch.tensor(x/SCALE,dtype=torch.float32)


def ridge(x,y,alpha=.01):
    mx,my=x.mean(0),y.mean(0)
    a=x-mx
    beta=np.linalg.solve(a.T@a+alpha*np.eye(a.shape[1]),a.T@(y-my))
    return lambda v:(v-mx)@beta+my


def fit(source,future,name,seed):
    torch.manual_seed(seed)
    model=Model(name)
    params=[p for p in model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=.002,weight_decay=.001)
    x,y=scaled(source),scaled(future)
    log=[]
    rng=np.random.default_rng(seed)
    for step in range(450):
        if step==350:
            opt.param_groups[0]['lr']=.0005
        batch=rng.integers(len(x),size=64)
        opt.zero_grad(set_to_none=True)
        loss=model.objective(x[batch],y[batch])
        loss.backward()
        nn.utils.clip_grad_norm_(params,2.,error_if_nonfinite=True)
        opt.step()
        model.update_teacher()
        if step in (0,99,349,449):
            log.append(dict(model=name,seed=seed,step=step+1,loss=loss.item(),
                            parameters=sum(p.numel() for p in params)))
    model.eval().requires_grad_(False)
    if model.latent:
        z=model.teacher(y).numpy().reshape(-1,32).astype(float)
        reader=ridge(z,future.reshape(-1,25))
    else:
        reader=lambda p:p*SCALE

    @torch.no_grad()
    def forecast(s):
        return reader(model(scaled(s))[0].numpy().astype(float))
    return forecast,log


def features(source):
    a=source.reshape(len(source),3,50)/SCALE
    return np.concatenate([np.repeat(a[:,:1],2,axis=1),a[:,1:]],axis=-1).reshape(-1,100)


def squared(x,y):
    return np.maximum(0,(x*x).sum(1)[:,None]+(y*y).sum(1)-2*x@y.T)


def simple(source,future,multiplier=1.):
    x=features(source)
    y=future.reshape(-1,75)
    linear=ridge(x,y)
    d=squared(x,x)
    bandwidth=np.median(d)*multiplier
    k=np.exp(-d/(2*bandwidth))
    beta=np.linalg.solve(k+.01*np.eye(len(k)),y-y.mean(0))

    def predict(s):
        a=features(s)
        kernel=np.exp(-squared(a,x)/(2*bandwidth))@beta+y.mean(0)
        return dict(zero=np.broadcast_to(y.mean(0).reshape(1,1,3,25),(len(s),2,3,25)),
                    ridge=linear(a).reshape(-1,2,3,25),kernel=kernel.reshape(-1,2,3,25))
    return predict
