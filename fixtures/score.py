"""Family-paired development scores in physical units. No model selection or training."""
import argparse
import csv
import hashlib
from pathlib import Path
import numpy as np

from forecast import write
from ident_inverse import predict,independent
from models import SEEDS,NAMES
from paired import targets
from panels import PANELS,public,outcomes

BASES=('zero','ridge','kernel')
CONTROLS=BASES+('direct','gru','direct_all')


def read_predictions(path,paired=False):
    pred={}
    for seed in (*SEEDS,None):
        name='simple' if seed is None else str(seed)
        stem=('pairs_'+name if paired else ('simple' if seed is None else 'predictions_'+name))
        with np.load(path/(stem+'.npz'),allow_pickle=False) as data:
            assert set(data.files)==set(BASES if seed is None else NAMES)
            for key in data.files:
                x=data[key]
                expected=384 if paired else 1152
                if x.shape!=(expected,2,3,25) or not np.isfinite(x).all():
                    raise ValueError(f'Bad forecast {stem} {key}')
                pred.setdefault(key,[]).append(x)
    return {k:np.stack(v) for k,v in pred.items()}


def effect(x):
    return x[...,0,:,:]-x[...,1,:,:]


def measures(p,y):
    # fits, families, surfaces, speeds, ticks
    error=p-y
    e=effect(error)
    a=e[...,9]
    return dict(signed=(a**2).mean(-1),action=(a[...,2]-a[...,0])**2,
                trajectory=(e**2).mean((-1,-2)),absolute=(error**2).mean((-1,-2,-3)))


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x,dtype='<f8').tobytes()).hexdigest()


def decompose(pred,truth):
    # fits, laws, families, command
    t=effect(truth)[...,9]
    d=effect(pred)[...,9].reshape(len(pred),2,len(t[0]),3)-t
    mid=np.mean(d.mean(1)**2)
    half=np.mean(((d[:,1]-d[:,0])*.5)**2)
    total=np.mean(d**2)
    np.testing.assert_allclose(total,mid+half,atol=1e-12)
    return dict(rmse_mm=np.sqrt(total),mean_component_mm=np.sqrt(mid),
                half_gap_component_mm=np.sqrt(half),
                weak_floor_mm=np.sqrt(np.mean(((t[1]-t[0])*.5)**2)))


def summarize(path,out):
    pred=read_predictions(path)
    pairs=read_predictions(path,True)
    out.mkdir(exist_ok=True,parents=True)
    truth=targets()
    write(out/'paired.csv',[dict(model=name,**decompose(x,truth)) for name,x in pairs.items()])
    stats,contrasts,individual,logs,errors=[],[],[],[],[]
    for seed in SEEDS:
        with (path/f'train_{seed}.csv').open() as f:
            logs.extend(csv.DictReader(f))
    write(out/'training.csv',logs)
    for index,panel in enumerate(PANELS):
        x,l=public(panel)
        model={k:v[:,index*384:(index+1)*384] for k,v in pred.items()}
        # Each physics inverse knows the law family. Only one receives the level.
        for key,arg in [('physics',None),('physics_known_level',l)]:
            model[key]=predict(x,arg)[None]
        model["physics_independent"]=independent(x)[None]
        y=outcomes(panel)
        losses={}
        groups={'all':np.arange(192),'first':np.arange(96),'second':np.arange(96,192)}
        groups.update({f'level{v}':np.flatnonzero(l==v) for v in np.unique(l)})
        for name,f in model.items():
            p=f[:,:192]
            metrics=measures(p,y)
            if name in NAMES or name in BASES:
                metrics['rotated_body']=measures(f[:,192:],y)['signed']
                metrics['mean_command']=measures(p.mean(-2,keepdims=True),y)['signed']
            losses[name]=metrics['signed'].mean(0)
            for subset,ids in groups.items():
                row=dict(panel=panel,model=name,group=subset,n=len(ids))
                for k in ('signed','action','trajectory','absolute','rotated_body','mean_command'):
                    row[k+'_mm']=np.sqrt(metrics[k][:,ids].mean()) if k in metrics else ''
                stats.append(row)
            for j,u in enumerate(p):
                individual.append(dict(panel=panel,model=name,seed=SEEDS[j] if len(p)>1 else '',
                                       signed_mm=np.sqrt(metrics['signed'][j].mean()),sha256=digest(u)))
        for j in range(len(x)):
            errors.append(dict(panel=panel,family=j,level=l[j],**{k:v[j] for k,v in losses.items()}))
        rng=np.random.default_rng(150017)
        resamples=rng.integers(len(y),size=(2000,len(y)))
        for candidate in ('jepa','persistent','interventions','scales','combined'):
            c=losses[candidate]
            for other,v in losses.items():
                if other==candidate:
                    continue
                gap=v-c
                lo,hi=np.quantile(gap[resamples].mean(1),[.025,.975])
                contrasts.append(dict(panel=panel,candidate=candidate,other=other,
                                  gain_mm2=gap.mean(),lo_mm2=lo,hi_mm2=hi,
                                  first_mm2=gap[:96].mean(),second_mm2=gap[96:].mean(),
                                  rmse_reduction=1-np.sqrt(c.mean()/v.mean())))
    for key,rows in [('summary',stats),('fits',individual),('contrasts',contrasts),('family_mse',errors)]:
        write(out/(key+'.csv'),rows)


if __name__=='__main__':
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('forecasts',type=Path)
    args.add_argument('out',type=Path)
    params=args.parse_args()
    summarize(params.forecasts,params.out)
