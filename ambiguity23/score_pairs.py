"""Score selected mechanical pairs after the source-only search."""
import argparse
import csv
from pathlib import Path
import numpy as np
from scipy.integrate import quad
from scipy.special import expit, log_ndtr, ndtr

from search import (BLOCK, KY, NOISE, PACKETS, PARAMS, SOURCE, detector_rows, integrate,
                    originals, searches, traces, view)
from experiment import ACTIONS, outcomes


def answers(p, mode, switch, dt):
    m = p[:, 0, None, None]
    k, tau = p[:, [1, 3], None], p[:, [2, 4], None]
    x = integrate(m, k, tau, ACTIONS, mode, switch, dt)
    return x[:, 0, :, 9] - x[:, 1, :, 9]


def batched(data, mode, switch, dt):
    # Identical matches recur across prefixes. Only deduplicate solver inputs.
    packets = [data[switch, *key][0] for key in PACKETS]
    merged, inverse = np.unique(np.concatenate(packets), axis=0, return_inverse=True)
    values = np.concatenate([answers(chunk, mode, 1-switch, dt)
                             for chunk in np.array_split(merged, 1+len(merged)//1500)])
    return dict(zip(PACKETS, np.split(values[inverse], len(packets)), strict=True))


def distances(cost):
    # The body measurement is shared. Never concatenate two full single calls.
    return np.sqrt(cost.sum(axis=1)), np.sqrt(cost[:, :1]+cost[:, 1:])


def metrics(cost, a, b):
    d, calls = distances(cost)
    gap = abs(a-b)
    error = ndtr(-.5*d)
    with np.errstate(divide='ignore'):
        log_floor = np.log(gap) + .5*(log_ndtr(-.5*d[:, None])-np.log(2.))
    return d, calls, gap, error, log_floor


def summarize(key, p, costs, a, b):
    d, calls, gap, error, log_floor = metrics(costs['best'], a, b)
    low = error >= .10
    large = gap.max(axis=1) >= 1.
    summary = dict(**key, families=len(a), ambiguous=low.sum(), gap_ge_1=large.sum(),
                   ambiguous_large=(low & large).sum(), min_joint_sd=d.min(),
                   median_joint_sd=np.median(d), max_gap_mm=gap.max(),
                   sign_families=np.any(a*b < 0, axis=1).sum())
    for i, label in enumerate('AB'):
        summary['min_'+label+'_sd'] = calls[:, i].min()
        summary['ambiguous_'+label] = (ndtr(-.5*calls[:, i]) >= .1).sum()
    for j, label in enumerate(('24','42','60')):
        summary['rms_'+label+'_mm'] = np.sqrt(np.mean(gap[:, j]**2))
        summary['flips_'+label] = (a[:, j]*b[:, j] < 0).sum()
    for method in ('fixed', 'grid', 'same', 'projection'):
        joint, single = distances(costs[method]) if method in costs else (None, None)
        summary[method+'_min_sd'] = joint.min() if joint is not None else ''
        summary[method+'_median_sd'] = np.median(joint) if joint is not None else ''
        summary[method+'_min_call_sd'] = single.min() if single is not None else ''
        summary[method+'_ambiguous'] = (ndtr(-.5*joint) >= .1).sum() if joint is not None else ''
    i, j = np.unravel_index(log_floor.argmax(), log_floor.shape)
    idx = (key['block']-1)*BLOCK+i
    witness = dict(**key, family=idx, speed_m_s=ACTIONS[j], joint_sd=d[i], A_sd=calls[i,0],
                   B_sd=calls[i,1], error=error[i], origin_mm=a[i,j], match_mm=b[i,j],
                   gap_mm=gap[i,j], floor_mm=np.exp(log_floor[i,j]),
                   log10_floor_mm=log_floor[i,j]/np.log(10.),
                   **dict(zip(PARAMS, p[i], strict=True)))
    return summary, witness


def bayes_rmse(d, gap):
    """Equal-prior posterior-mean risk, integrated in the 1-D sufficient statistic."""
    def f(z):
        return np.exp(-z*z/2) * expit(-d*d/2+d*z) / np.sqrt(2*np.pi)
    return gap*np.sqrt(.5*quad(f, -np.inf, np.inf, epsabs=1e-13)[0])


def refine(witness):
    mode, b, idx = witness['mode'], witness['origin'], witness['family']
    packet = witness['speeds']
    p = originals()[[idx]]
    q = np.array([[witness[k] for k in PARAMS]])
    for step in (1., .5):
        x, y = [view(traces(args, mode, state, step/1000), packet, 40)
                for args, state in ((p,b), (q,1-b))]
        a, c = [answers(args, mode, state, step/1000)[0] for args, state in ((p,b), (q,1-b))]
        d = np.linalg.norm(x-y)/NOISE
        e = ndtr(-.5*d)
        j = list(ACTIONS).index(witness['speed_m_s'])
        gap = abs(a[j]-c[j])
        if step == 1.:
            np.testing.assert_allclose([d, a[j], c[j]],
                                       [witness['joint_sd'], witness['origin_mm'], witness['match_mm']],
                                       rtol=0, atol=1e-10)
            ref_error, ref_large, ref_answers = e, abs(a-c).max() >= 1, np.stack((a,c))
        drift = abs(np.stack((a,c))-ref_answers).max()
        change = (e >= .1) != (ref_error >= .1) or (abs(a-c).max() >= 1) != ref_large
        yield dict(speeds=packet, domain=witness['domain'], mode=mode, origin=b, family=idx,
                   dt_ms=step, speed_m_s=ACTIONS[j], joint_sd=d, error=e, origin_mm=a[j],
                   match_mm=c[j], gap_mm=gap, floor_mm=gap*np.sqrt(e/2),
                   bayes_mm=bayes_rmse(d,gap), max_answer_drift_mm=drift,
                   flag=int(change or drift > .01))


def write(path, rows):
    with path.open('w',newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        for row in rows:
            writer.writerow({k: format(x,'.14g') if isinstance(x,(float,np.floating)) else x
                             for k,x in row.items()})


def run(out):
    np.testing.assert_array_equal(SOURCE, [.15, .50])
    np.testing.assert_array_equal(ACTIONS, [.24, .42, .60])
    if BLOCK != 192 or NOISE != .05:
        raise RuntimeError('Source contract changed')
    tables, witnesses, detections, changes, flips = [], [], [], [], []
    for mode in KY:
        previous = {}
        for step in (2, 1):
            dt = step/1000
            means, data = searches(mode, dt)
            if step == 2:
                detections.extend(detector_rows(mode, means))
            for origin in (0, 1):
                raw = outcomes(mode, origin, dt)
                truth = raw[:, 0, :, 9]-raw[:, 1, :, 9]
                matched = batched(data, mode, origin, dt)
                for packet in PACKETS:
                    speeds, ms, domain = packet
                    p, costs = data[origin, *packet]
                    key = dict(mode=mode, origin=origin, speeds=speeds, ms=ms, domain=domain)
                    pair = matched[packet]
                    d, _, gap, error, _ = metrics(costs['best'], truth, pair)
                    current = np.column_stack((error, gap.max(axis=1)))
                    if step == 2:
                        previous[origin, packet] = current, p
                    else:
                        old, old_p = previous[origin, packet]
                        changed = (current >= [.1,1.]) != (old >= [.1,1.])
                        changes.append(dict(**key, different_match=np.any(p != old_p,axis=1).sum(),
                                            different_error=changed[:,0].sum(),
                                            different_gap=changed[:,1].sum(),
                                            different_joint=(np.all(current >= [.1,1.],1)
                                                             != np.all(old >= [.1,1.],1)).sum()))
                        for i in np.flatnonzero(changed.any(axis=1)):
                            flips.append(dict(**key, family=i, error_2ms=old[i,0], error_1ms=error[i],
                                              gap_2ms=old[i,1], gap_1ms=current[i,1]))
                    for block, ids in enumerate((slice(0,BLOCK), slice(BLOCK,None)), 1):
                        row, witness = summarize(dict(**key,dt_ms=step,block=block), p[ids],
                                                {k:v[ids] for k,v in costs.items()}, truth[ids], pair[ids])
                        tables.append(row)
                        witnesses.append(witness)
            print(mode, step, 'ms complete', flush=True)
    refined = []
    for packet, domain in [('both','all'),('both','high'),('fast','all')]:
        options = [w for w in witnesses if w['dt_ms']==1 and w['ms']==40 and
                   w['speeds']==packet and w['domain']==domain]
        w = min(options, key=lambda x:(-x['log10_floor_mm'],x['family'],x['speed_m_s']))
        refined.extend(refine(w))
    out.mkdir(exist_ok=True, parents=True)
    for name, rows in [('summary',tables),('witnesses',witnesses),('detector',detections),
                       ('refinement',refined),('sensitivity',changes)]:
        write(out/(name+'.csv'), rows)
    if flips:
        write(out/'disagreements.csv', flips)
    else:
        (out/'disagreements.csv').write_text('mode,origin,speeds,ms,domain,family,error_2ms,error_1ms,gap_2ms,gap_1ms\n')
    if any(w['flag'] for w in refined):
        raise RuntimeError('Inspect refined examples')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('out',type=Path)
    run(cli.parse_args().out)
