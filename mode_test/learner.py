"""Fit on the three single-body laws. No access to evaluation inputs or outcomes."""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
import torch

from experiment import training,save
from models import Model,scaled,SCALE,ridge

SEEDS=tuple(range(1801,1807))
METHODS=('interventions','fixed','jepa','direct_both','direct','signed')


def build(name,seed):
    torch.manual_seed(seed)
    return Model({'fixed':'interventions','signed':'direct'}.get(name,name))


def train(path,name,seed):
    x,y=map(scaled,training())
    model=build(name,seed)
    params=[p for p in model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=.002,weight_decay=.001)
    rng=np.random.default_rng(seed)
    for step in range(450):
        if step==350:
            opt.param_groups[0]['lr']=.0005
        batch=rng.integers(len(x),size=64)
        opt.zero_grad(set_to_none=True)
        if name=='signed':
            e=model(x[batch])[0]-y[batch]
            loss=(e[:,0,:,9]-e[:,1,:,9]).square().mean()
        else:
            loss=model.objective(x[batch],y[batch])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,2.,error_if_nonfinite=True)
        opt.step()
        if name!='fixed':
            model.update_teacher()
        if step in (0,99,349,449):
            yield dict(name=name,seed=seed,step=step+1,loss=loss.item())
    np.savez(path/f'{name}_{seed}.npz',**{k:v.detach().numpy() for k,v in model.state_dict().items()})


def load_model(path,name,seed):
    model=build(name,seed)
    with np.load(path/f'{name}_{seed}.npz',allow_pickle=False) as data:
        if name=='fixed':
            for key,v in model.teacher.state_dict().items():
                np.testing.assert_array_equal(v.numpy(),data['teacher.'+key])
        model.load_state_dict({k:torch.from_numpy(data[k]) for k in data.files})
    model.eval().requires_grad_(False)
    if model.latent:
        y=training()[1]
        z=model.teacher(scaled(y)).numpy().reshape(-1,32).astype(float)
        return model,ridge(z,y.reshape(-1,25))
    return model,lambda v:v*SCALE


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    cli.add_argument('seed',type=int,choices=SEEDS)
    args=cli.parse_args()
    args.folder.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows=[]
    for name in METHODS:
        rows.extend(train(args.folder,name,args.seed))
        print(name,args.seed,rows[-1]['loss'],flush=True)
    save(args.folder/f'train_{args.seed}.csv',rows)
