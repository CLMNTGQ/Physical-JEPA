"""Exploratory factorial control. Reuse the initial forecasts for overlapping cells."""
import argparse
from pathlib import Path

import numpy as np
import torch

from forecast import probes,write
from models import EXTRA,SEEDS,fit,simple
from panels import PANELS,public,outcomes
from score import read_predictions,measures,digest

MODELS=('direct','direct_action','direct_support','direct_both',
        'jepa','jepa_action','jepa_support','interventions','kernel','kernel_short','kernel_long')


def generate(path,seed):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    x,_=public('fit')
    y=outcomes('fit')
    unseen=np.concatenate([probes(public(p)[0]) for p in PANELS])
    results={}
    for name in EXTRA:
        fn,_=fit(x,y,name,seed)
        results[name]=fn(unseen)
    if seed==SEEDS[0]:
        for label,width in [('short',.25),('long',4.)]:
            results['kernel_'+label]=simple(x,y,width)(unseen)['kernel']
    np.savez(path/f'factorial_{seed}.npz',**results)


def summarize(path,out):
    predictions=read_predictions(path)
    more={}
    for seed in SEEDS:
        with np.load(path/f'factorial_{seed}.npz',allow_pickle=False) as data:
            for k,v in data.items():
                more.setdefault(k,[]).append(v)
    predictions.update({k:np.stack(v) for k,v in more.items()})
    rows,individual,comparisons=[],[],[]
    for i,panel in enumerate(PANELS):
        y=outcomes(panel)
        values={}
        for name in MODELS:
            full=predictions[name][:,i*384:(i+1)*384]
            p=full[:,:192]
            metrics=measures(p,y)
            metrics['mean_command']=measures(p.mean(-2,keepdims=True),y)['signed']
            metrics['rotated_body']=measures(full[:,192:],y)['signed']
            a=values[name]=metrics['signed'].mean(0)
            rows.append(dict(panel=panel,model=name,
                             **{k+'_mm':np.sqrt(v.mean()) for k,v in metrics.items()},
                             first_mm=np.sqrt(a[:96].mean()),second_mm=np.sqrt(a[96:].mean())))
            for j,u in enumerate(p):
                individual.append(dict(panel=panel,model=name,seed=SEEDS[j] if len(p)>1 else '',
                                       signed_mm=np.sqrt(metrics['signed'][j].mean()),sha256=digest(u)))
        d=values['direct']-values['direct_both']
        j=values['jepa']-values['interventions']
        diffs=dict(direct_gain=d,jepa_gain=j,extra_gain=j-d,
                   direct_minus_jepa=values['direct_both']-values['interventions'])
        for name in ('kernel','kernel_short','kernel_long','jepa_action','jepa_support'):
            diffs[name+'_minus_interventions']=values[name]-values['interventions']
        resamples=np.random.default_rng(150017).integers(len(y),size=(2000,len(y)))
        for key,z in diffs.items():
            lo,hi=np.quantile(z[resamples].mean(1),[.025,.975])
            comparisons.append(dict(panel=panel,contrast=key,mean_mm2=z.mean(),lo_mm2=lo,
                                    hi_mm2=hi,first_mm2=z[:96].mean(),second_mm2=z[96:].mean()))
    for name,r in [('matched',rows),('matched_fits',individual),('matched_contrasts',comparisons)]:
        write(out/(name+'.csv'),r)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('forecasts',type=Path)
    opt=cli.add_mutually_exclusive_group(required=True)
    opt.add_argument('--seed',type=int,choices=SEEDS)
    opt.add_argument('--score',type=Path)
    args=cli.parse_args()
    if args.seed:
        generate(args.forecasts,args.seed)
    else:
        summarize(args.forecasts,args.score)
