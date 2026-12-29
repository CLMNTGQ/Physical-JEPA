"""Score stored forecasts. No evaluation information is returned to the models."""
from argparse import ArgumentParser
import csv
import hashlib
from pathlib import Path
import numpy as np
import torch

from experiment import CASES,BLOCK,save,outcomes
from learner import SEEDS,load_model,scaled

N=2*BLOCK
CANDIDATE='interventions'


def effect(x):
    return x[...,0,:,:]-x[...,1,:,:]


def rms(x):
    return np.sqrt(np.mean(np.square(x)))


def phase_indices(y):
    # Half-open sampled event definitions. Use only material A for both predictions.
    x=y[:,0]
    prev=np.concatenate((np.zeros_like(x[...,:1]),x[...,:-1]),axis=-1)
    following=np.concatenate((x[...,1:],x[...,-1:]),axis=-1)
    hit1=(x>0)&(prev<x)&(following<x)
    hit2=(prev>0)&(x<=0)
    hit3=(x<0)&(prev>x)&(following>x)
    hit4=(prev<0)&(x>=0)
    for name,hit in zip(('peak','return','minimum','rebound'),(hit1,hit2,hit3,hit4)):
        i,j=np.where(hit.any(-1))
        t=hit.argmax(-1)[i,j]
        w=np.ones(len(t))
        if name in ('return','rebound'):
            a,b=prev[i,j,t],x[i,j,t]
            w=a/(a-b)
        yield name,i,j,t,w


def resampling():
    rng=np.random.default_rng(180012)
    return np.column_stack([rng.integers(b,b+BLOCK,(5000,BLOCK)) for b in (0,BLOCK)])


def compare(x,ref,indices):
    gap=ref.mean(0)-x.mean(0)
    lo,hi=np.quantile(gap[indices].mean(1),[.025,.975])
    loo=[]
    for j in range(len(x)):
        alt=np.delete(ref,j,0) if len(ref)==len(x) else ref
        loo.append(alt.mean()-np.delete(x,j,0).mean())
    return dict(gain_mm2=gap.mean(),lo_mm2=lo,hi_mm2=hi,first_mm2=gap[:BLOCK].mean(),
                second_mm2=gap[BLOCK:].mean(),min_leave_seed_mm2=min(loo),
                max_leave_seed_mm2=max(loo),reduction=1-np.sqrt(x.mean()/ref.mean()) if ref.mean() else '')


def run(folder,out):
    torch.set_num_threads(1)
    out.mkdir(exist_ok=True,parents=True)
    with np.load(folder/'predictions.npz',allow_pickle=False) as data:
        pred={k:data[k] for k in data.files}
    summary,fits,curves,phases,contrasts,changes,accuracy,steps=[],[],[],[],[],[],[],[]
    errors={}
    idx=resampling()
    for c,key in enumerate(CASES):
        meta=dict(mode=key[0],threshold=key[1])
        y=outcomes(*key)
        target=effect(y)
        drift=abs(target-effect(outcomes(*key,dt=.001)))
        steps.append(dict(**meta,max200_mm=drift[...,9].max(),max_path_mm=drift.max()))
        if drift[...,9].max()>=.01:
            raise RuntimeError(f'Numerical hold {key}')
        case={k:v[:,c] for k,v in pred.items()}
        case['zero']=np.zeros_like(y)[None]
        for name in ('interventions','fixed','jepa'):
            readers=[]
            for seed in SEEDS:
                model,reader=load_model(folder,name,seed)
                readers.append(reader(model.teacher(scaled(y)).numpy().astype(float)))
            case[name+'_true']=np.stack(readers)
        errors[key]={}
        for name,f in case.items():
            a=f[:,:N]
            e=effect(a)-target
            primary=e[...,9]
            errors[key][name]=primary
            signed=name=='signed'
            summary.append(dict(**meta,model=name,rmse_mm=rms(primary),first_mm=rms(primary[:,:BLOCK]),
                           second_mm=rms(primary[:,BLOCK:]),action_mm=rms(primary[...,2]-primary[...,0]),
                           window_mm='' if signed else rms(e[...,7:12]),path_mm='' if signed else rms(e),
                           absolute_mm='' if name in ('signed','signed_kernel','zero') else rms(a-y),
                           rotated_mm=rms((effect(f[:,N:])-target)[...,9]) if f.shape[1]>N else '',
                           mean_command_mm=rms((effect(a).mean(-2,keepdims=True)-target)[...,9])))
            for j,p in enumerate(a):
                fits.append(dict(**meta,model=name,seed=SEEDS[j] if len(a)>1 else '',
                            rmse_mm=rms(primary[j]),sha256=hashlib.sha256(p.astype('<f8').tobytes()).hexdigest()))
            if signed:
                continue
            for t in range(25):
                curves.append(dict(**meta,model=name,ms=(t+1)*20,rmse_mm=rms(e[...,t])))
            for event,i,j,t,w in phase_indices(y):
                r=e[:,i,j,t]*w+e[:,i,j,np.maximum(0,t-1)]*(1-w)
                phases.append(dict(**meta,model=name,event=event,n=len(t),total=N*3,
                         median_ms=np.median((t+w)*20) if len(t) else '',rmse_mm=rms(r) if len(t) else ''))
        losses={k:(v**2).mean(-1) for k,v in errors[key].items()}
        for name,x in losses.items():
            if name!=CANDIDATE:
                contrasts.append(dict(**meta,model=name,**compare(losses[CANDIDATE],x,idx)))
        for i in range(N):
            accuracy.append(dict(**meta,family=i,**{k:v[:,i].mean() for k,v in losses.items()}))
    for base in ('locked','plain'):
        for mode in ('low','mobile','high'):
            for b in (0,1):
                u=errors[base,b]
                v=errors[mode,b]
                shift={k:((v[k]-u[k])**2).mean(-1) for k in v}
                for name,x in shift.items():
                    gain=(v[name]**2-v[CANDIDATE]**2)-(u[name]**2-u[CANDIDATE]**2)
                    changes.append(dict(base=base,mode=mode,threshold=b,model=name,
                        rmse_mm=np.sqrt(x.mean()),advantage_shift_mm2=gain.mean(),
                        **compare(shift[CANDIDATE],x,idx)))
    for name,rows in [('summary',summary),('fits',fits),('phase',phases),('curves',curves),
                      ('contrasts',contrasts),('change',changes),('numerics',steps)]:
        save(out/(name+'.csv'),rows)
    for mode in ('mixed','plain','locked','low','mobile','high'):
        save(out/f'errors_{mode}.csv',(r for r in accuracy if r['mode']==mode))
    log=[]
    for seed in SEEDS:
        with (folder/f'train_{seed}.csv').open() as f:
            log.extend(csv.DictReader(f))
    save(out/'training.csv',log)


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('folder',type=Path)
    cli.add_argument('out',type=Path)
    args=cli.parse_args()
    run(args.folder,args.out)
