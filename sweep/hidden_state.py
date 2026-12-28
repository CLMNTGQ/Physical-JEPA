"""Analytical twin test for fixed-material memory. No simulation or fitting."""
import argparse
from itertools import product
from math import exp, sqrt
from pathlib import Path
from statistics import mean

from common import save

REST = (100, 1000)
LINKS = {
    'linked': [(s, s) for s in REST],
    'independent': list(product(REST, REST)),
    'reversed': list(zip(REST, reversed(REST))),
}
FORCES = (7., 9.)
ACTIONS = (1, 2)
GAP = 7.9


def history(rest):
    """Past externally controlled displacement in 20 ms bins. Query at rest."""
    if rest not in REST:
        raise ValueError('Unspecified preparation')
    return tuple(5. if rest < age <= rest + 400 else 0. for age in range(1400, 0, -20))


def trace_state(h):
    alpha = exp(-20/800)
    r = 0.
    for z in h:
        r = alpha*r + (1.-alpha)*z
    return r


def balance(force, r, memory, extra):
    """Return compression in mm given applied force N and stored length mm."""
    k = 1.1 + .9*memory
    f = force + .9*memory*r
    if extra and f > GAP*k:
        return (f+2.5*GAP)/(k+2.5)
    return f/k


def independent_root(force, rest, memory, extra):
    """Solve the mechanical equation numerically using the closed-form twin state."""
    r = 5*(1-exp(-400/800))*exp(-rest/800)
    lo, hi = 0., 20.
    for _ in range(70):
        x = (lo+hi)/2
        residual = 1.1*x + .9*memory*(x-r) + 2.5*extra*max(x-GAP, 0.) - force
        if residual < 0:
            lo = x
        else:
            hi = x
    return (lo+hi)/2


def predict(source_history, bins, pairs, force, memory, extra):
    """Uniform prior over declared pairings, conditioned only on observed suffix."""
    compatible = [dest for src, dest in pairs
                  if history(src)[-bins:] == source_history[-bins:]]
    return mean(balance(force,trace_state(history(d)),memory,extra) for d in compatible)


def run(out):
    rows, summary = [], []
    for m, g, mode in product((False,True),(False,True),LINKS):
        key = dict(material='memory' if m else 'elastic', gap='on' if g else 'off', link=mode)
        residuals = []
        for f, a, (s,t) in product(FORCES,ACTIONS,LINKS[mode]):
            force = f*a
            y = independent_root(force,t,m,g)
            ref = balance(force,trace_state(history(t)),m,g)
            if abs(y-ref)>1e-10:
                raise ArithmeticError('Force law mismatch')
            # Use the verified analytical reference to avoid spurious rounding noise.
            estimates = dict(
                reset=balance(force,0.,m,g),
                assume_link=balance(force,trace_state(history(s)),m,g),
                **{f'optimal_{n*20}ms':predict(history(s),n,LINKS[mode],force,m,g)
                   for n in (5,20,70)})
            rows.append(dict(**key,body_N=f,action=a,source_rest_ms=s,destination_rest_ms=t,
                             truth_mm=ref,engaged=int(g and ref>GAP),**estimates))
            residuals.append({k:(v-ref)**2 for k,v in estimates.items()})
        summary.append(dict(**key,queries=len(residuals),
                            **{k+'_rmse_mm':sqrt(mean(r[k] for r in residuals))
                               for k in residuals[0]}))
    out.mkdir(exist_ok=True,parents=True)
    save(out/'analytical_cases.csv',rows)
    save(out/'analytical.csv',summary)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('out',type=Path)
    run(cli.parse_args().out)
