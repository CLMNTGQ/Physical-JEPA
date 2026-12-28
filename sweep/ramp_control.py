"""Privileged evaluation of reduced force balances on a prescribed ramp. No fit."""
import argparse
import csv
from functools import lru_cache
import hashlib
from itertools import product
import math
from pathlib import Path

from common import save

DIGEST = 'c6cf1c04f7f3194d071134ffdcac876af2fa6f6484bf3156abf53aa03f88f9d2'
HORIZONS = (600,2400,8000)


def compression(force, r, k, km, gap):
    # At the boundary the two branches agree. All mechanical quantities in SI.
    z = (force+km*r)/(k+km)
    if gap and z>.0079:
        return (force+km*r+2500*.0079)/(k+km+2500)
    return z


@lru_cache(maxsize=None)
def forecast(payload, law, enabled, dynamic, step_us, damped=False):
    if law not in ('memory','elastic','relaxed') or step_us not in (125.,62.5):
        raise ValueError('Unregistered comparator')
    k = 2000 if law=='elastic' else 1100
    km = 900 if dynamic and law=='memory' else 0
    weight = (.820658+payload/1000)*9.81
    rate = -math.expm1(-step_us/800000)
    n = round(8000000/step_us)
    ramp = round(600000/step_us)
    horizon = {round(h*1000/step_us):h for h in HORIZONS}
    r = 0.
    z = 0.
    dt = step_us*1e-6

    def velocity(force, x, state):
        extra = 2500*max(x-.0079,0.) if enabled else 0.
        return (force-k*x-km*(x-state)-extra)/16.

    crossing = None
    samples = {}
    for i in range(1,n+1):
        if i<=ramp:
            f_mid = weight*.5*(1-math.cos(math.pi*(i-.5)/ramp))
            f_end = weight*.5*(1-math.cos(math.pi*i/ramp))
        else:
            f_mid = f_end = weight
        if damped:
            f0 = weight*.5*(1-math.cos(math.pi*(i-1)/ramp)) if i<=ramp else weight
            mid_z = z+.5*dt*velocity(f0,z,r)
            mid_r = r+.5*dt*(z-r)/.8 if km else 0.
            z += dt*velocity(f_mid,mid_z,mid_r)
            if km:
                r += dt*(mid_z-mid_r)/.8
        else:
            if km:
                r += rate*(compression(f_mid,r,k,km,enabled)-r)
            z = compression(f_end,r,k,km,enabled)
        if enabled and z>.0079 and crossing is None:
            crossing = i*step_us/1000
        if i in horizon:
            samples[horizon[i]]=1000*z
    return crossing,samples


def evaluate(file,out):
    if hashlib.sha256(file.read_bytes()).hexdigest()!=DIGEST:
        raise ValueError('Unexpected fixture table')
    with file.open() as f:
        rows=list(csv.DictReader(f))
    keys={(int(r['level']),int(r['payload_g']),r['material'],r['gap'],float(r['dt_ms'])) for r in rows}
    if len(rows)!=108 or keys!=set(product((1,2),(0,35,95),('memory','elastic','relaxed'),
                                          ('on','off'),(2.5,1.25,.625))):
        raise ValueError('Incomplete table')
    output=[]
    for r in rows:
        for mode in ('static','one_state','damped'):
            args = (int(r['payload_g']),r['material'],r['gap']=='on',mode!='static')
            t,x=forecast(*args,125.,damped=mode=='damped')
            u,y=forecast(*args,62.5,damped=mode=='damped')
            if (t is None)!=(u is None):
                raise ArithmeticError('Comparator changed regime')
            observed=float(r['first_above_ms']) if int(r['ever_engaged']) else None
            event_error=(t is None)!=(observed is None)
            timing=None if (event_error or t is None) else abs(t-observed)
            a={k:r[k] for k in ('level','payload_g','material','gap','dt_ms')}
            d={f'error_{h}_mm':abs(x[h]-float(r[f'z{h}_mm'])) for h in HORIZONS}
            labels=sum((args[2] and x[h]>7.9)!=bool(int(r[f'engaged{h}'])) for h in HORIZONS)
            output.append(dict(**a,mode=mode,first_ms=t,actual_first_ms=observed,
                               event_error=int(event_error),timing_error_ms=timing,
                               horizon_disagreements=labels,**d,
                               grid_change_ms=None if t is None else abs(t-u),
                               grid_change_mm=max(abs(x[h]-y[h]) for h in HORIZONS)))
    save(out,output)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('input',type=Path)
    cli.add_argument('output',type=Path)
    opts=cli.parse_args()
    evaluate(opts.input,opts.output)
