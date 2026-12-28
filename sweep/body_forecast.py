"""Sensor-only forecasts under a second command, on separate exposed rigid starts."""
import argparse
from itertools import permutations, product
from pathlib import Path

import numpy as np

from body_sensors import ACTIONS, SEEDS, STEPS, load
from common import save

BLIND = ('empty','midpoint','calibration')
METHODS = (*BLIND,'copy','posture','history','known_mass')


def estimate(y,a,b):
    v = b-a
    denom = np.sum(v*v)
    if denom==0:
        return .5,1
    return float(np.sum((y-a)*v)/denom),0


def forecast(y,a0,ac,b0,bc):
    """Only five angular traces enter, with the three reference-movement inputs cut at 200 ms."""
    if any(t.shape!=(10,14) for t in (y,a0,ac)) or b0.shape!=bc.shape or b0.shape!=(14,):
        raise ValueError('Observation boundary')
    u,du = estimate(y[-1],a0[-1],ac[-1])
    v,dv = estimate(y,a0,ac)
    delta = bc-b0
    return dict(empty=b0,midpoint=b0+.5*delta,calibration=bc,copy=b0+y[-1]-a0[-1],
                posture=b0+u*delta,history=b0+v*delta),u,v,du,dv


def assemble(data,key):
    a,b,q,c,h,_,s,r,_,ms = key
    return (data[s,q,a,h][1:11,6:],data[r,0,a,h][1:11,6:],data[r,c,a,h][1:11,6:],
            data[r,0,b,h][ms//20,6:],data[r,c,b,h][ms//20,6:])


def cases(data):
    for (a,b),(q,c),(h,g),(s,r,t),ms in product(permutations(ACTIONS),permutations((35,95)),
            permutations(STEPS),permutations(SEEDS),(200,400)):
        inputs = assemble(data,(a,b,q,c,h,g,s,r,t,ms))
        outputs,u,v,du,dv = forecast(*inputs)
        # Only the privileged comparator is told the load ratio.
        outputs['known_mass'] = inputs[-2]+(q/c)*(inputs[-1]-inputs[-2])
        truth = data[t,q,b,g][ms//20,6:]
        errors = {k:np.mean((1000*(outputs[k]-truth))**2) for k in METHODS}
        yield dict(source=a,target=b,payload_g=q,calibration_g=c,ms=ms,reference_ms=h,
                   test_ms=g,observed_seed=s,template_seed=r,test_seed=t,
                   posture_weight=u,history_weight=v,flat_posture=du,flat_history=dv,**errors)


def summary(rows):
    for a,q,ms in product(ACTIONS,(35,95),(200,400)):
        group = [r for r in rows if (r['source'],r['payload_g'],r['ms'])==(a,q,ms)]
        if len(group)!=12:
            raise ValueError('Incomplete group')
        scores = {k:np.sqrt(np.mean([r[k] for r in group])) for k in METHODS}
        best = min(BLIND,key=scores.get)
        stable = {}
        for k in ('posture','history'):
            wins = sum(np.mean([r[k]-r[best] for r in group if r['test_seed']==s])<0 for s in SEEDS)
            stable[k+'_seed_wins'] = wins
            stable[k+'_pass'] = int(wins==3 and scores[k]<min(scores[best],scores['copy']))
        yield dict(source=a,target=group[0]['target'],payload_g=q,ms=ms,n=len(group),
                   **scores,best_blind=best,**stable)


def run(folder,out):
    data,times = load(folder)
    if min(times.values())<=400:
        raise ValueError('Reference reaches plate')
    out.mkdir(exist_ok=True,parents=True)
    records = list(cases(data))
    save(out/'errors_mrad2.csv',records)
    save(out/'rmse_mrad.csv',summary(records))


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    cli.add_argument('out',type=Path)
    args = cli.parse_args()
    run(args.folder,args.out)
