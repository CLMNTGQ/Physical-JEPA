"""Post hoc independent checks, holding the three archived pairs fixed over time."""
import argparse
import csv
from pathlib import Path
import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.special import log_ndtr
from scipy.stats import chi2, ncx2

from search import KY, TIMES, PARAMS, originals, traces, residual
from score_pairs import write


def response(m, k, t, v, on):
    # Independent one-mass implementation. State = position, momentum, memory.
    def rhs(time, state):
        x, momentum, z = state
        vel = momentum/m
        force = -k*x-3*vel-80*(x-z)-260*on*max(0., x-.01)
        return vel, force, (x-z)/t
    sol = solve_ivp(rhs, (0., .5), (0., m*v, 0.), method='DOP853',
                    t_eval=np.arange(1,26)/50, rtol=2e-12, atol=1e-14, max_step=.002)
    if not sol.success:
        raise RuntimeError(sol.message)
    return 1000*sol.y[0]


def answer(p, v, on):
    m, a, r, b, s = p
    return response(m,a,r,v,on)[9] - response(m,b,s,v,on)[9]


def posterior_log_rmse(d, gap):
    # Average posterior variance under the symmetric mixture at means ±d/2.
    # Scale the integration variable so the overlap region remains resolved.
    s = max(1., d/2)
    def density(u):
        z = u/s
        return np.exp(-z*z/2-np.logaddexp(d*z/2, -d*z/2))
    t = quad(density, 0, np.inf, epsabs=1e-12, epsrel=1e-12)[0]
    return np.log(gap) + .5*(-d*d/8 + np.log(t/(s*np.sqrt(2*np.pi))))


def rows(folder, name):
    with (folder / (name+'.csv')).open() as f:
        return list(csv.DictReader(f))


def fixed_pairs(folder):
    examples = [r for r in rows(folder, 'refinement') if float(r['dt_ms'])==1.]
    witnesses = rows(folder, 'witnesses')
    for r in examples:
        w, = [z for z in witnesses if z['ms']=='40' and z['dt_ms']=='1' and
              all(z[k]==r[k] for k in ('mode','speeds','domain','origin','family'))]
        i, b = int(w['family']), int(w['origin'])
        p, q = originals()[i], np.array([float(w[k]) for k in PARAMS])
        if r['mode'] != 'plain':
            raise ValueError('This check is specific to the three one-mass examples')
        v = float(w['speed_m_s'])
        a, c = answer(p,v,b), answer(q,v,1-b)
        if max(abs(a-float(w['origin_mm'])), abs(c-float(w['match_mm']))) > .01:
            raise ValueError('Inspect integration drift')
        # Use all 50 Hz readings, not only the requested endpoints.
        def all_readings(params, on):
            m, ka, ta, kb, tb = params
            speeds = (.5,) if w['speeds']=='fast' else (.15,.5)
            return np.array([[response(*args,u,on) for u in speeds] for args in
                             ((m,200.,.16), (1.,ka,ta), (1.,kb,tb))])
        diff = all_readings(p,b)-all_readings(q,1-b)
        for t in TIMES:
            d = np.linalg.norm(diff[..., :t//20])/.05
            log_risk = posterior_log_rmse(d, abs(a-c))
            yield dict(speeds=w['speeds'],domain=w['domain'],family=i,ms=t,origin_mm=a,
                       match_mm=c, joint_sd=d, log10_error=log_ndtr(-d/2)/np.log(10.),
                       log10_bayes_mm=log_risk/np.log(10.),bayes_mm=np.exp(log_risk))


def powers():
    for step in (2,1):
        for mode in KY:
            x = traces(originals(), mode, 1, step/1000)
            for ms in TIMES:
                df = 2*(ms//20)
                costs = np.sum(residual(x[..., :ms//20])**2, axis=-1)
                lam = np.min(costs[:, :1]+costs[:, 1:])
                yield dict(dt_ms=step,mode=mode,ms=ms,df=df,min_call_sd=np.sqrt(lam),
                           min_power=ncx2.sf(chi2.isf(.01, df),df,lam))


def run(folder):
    write(folder/'fixed_pairs.csv', list(fixed_pairs(folder)))
    write(folder/'power.csv', list(powers()))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    run(cli.parse_args().folder)
