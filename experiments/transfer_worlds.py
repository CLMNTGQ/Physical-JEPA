"""Independent transfer pilots. All forces are prescribed. No hardware model.

Each family is a 3 x 3 array of physical pairs. Six support pairs give two
paths to the target (0,0). Neither path contains a transition on that pair.
"""
from pathlib import Path
import numpy as np

WORLDS = ('push', 'spring')
SPLITS = ('train', 'read', 'dev', 'test')
FAMILIES = dict(train=512, read=128, dev=192)
HORIZONS = (.60, 1.40)
# Peak pulse amplitude in N and normalized offset. For the oscillator these
# are commanded travel in m and the fraction of time devoted to the rise.
MENUS = dict(push=((3., -.16), (4.1, .10), (5.3, -.08), (6.2, .13)),
             spring=((.23, .32), (.30, .58), (.34, .85), (.41, .40)))
T = 8
DT = .005


def plans(domain):
    return np.array([(h, a, b) for h in HORIZONS for a, b in MENUS[domain]])


def parameters(domain, split, n):
    rng = np.random.default_rng(550100+1000*WORLDS.index(domain)+SPLITS.index(split))
    # Target mass and two reference masses. Second property is on the body.
    row = rng.uniform(.72, 1.38, (n, 3))
    extra = rng.uniform(.78, 1.16, (n, 3))
    if split == 'test':
        extra[:, 0] = rng.uniform(1.18, 1.40, n)
    if domain == 'push':
        col = rng.uniform(.09, .30, (n, 3))
    elif domain == 'spring':
        col = rng.uniform(38., 122., (n, 3))
    else:
        raise ValueError(domain)
    return row, extra, col


def simulate(domain, mass, shape, column, actions, dt=DT):
    """Vectorized semi-implicit integration with unilateral dry-friction stops."""
    broadcast = np.broadcast_arrays(mass, shape, column)
    m, s, c = [a.reshape(-1, 1) for a in broadcast]
    actions = np.asarray(actions)
    assert np.unique(actions[:, 0]).size == 1
    total = int(round(actions[0, 0]/dt))
    assert total % T == 0
    amp, second = actions[:, 1], actions[:, 2]
    zero = np.zeros((len(m), len(actions)))
    x, y, theta, vx, vy, w, peak = [zero.copy() for _ in range(7)]
    records = []
    if domain == 'push':
        r = .085*s
        I = .5*m*r**2
        dv = 9.81*c*dt
        dw = .12*m*9.81*c*r*dt/I
    else:
        k, damping = c, 2*s*.16*np.sqrt(c*m)
    for i in range(total):
        t = (i+.5)/total
        if domain == 'push':
            # A local thrust on a disk with an offset contact. Prescribed
            # pulses, no collision solver. Separate friction bounds on twist.
            thrust = amp*np.sin(np.pi*t)**2
            vx += dt*thrust*np.cos(theta)/m
            vy += dt*thrust*np.sin(theta)/m
            speed = np.hypot(vx, vy)
            dry = np.maximum(0., 1-dv/np.maximum(speed, 1e-12))
            vx *= dry
            vy *= dry
            w -= dt*r*second*thrust/I
            w -= np.clip(w, -dw, dw)
            theta += dt*w
            x += dt*vx
            y += dt*vy
            rim = np.hypot(vx, vy)+r*abs(w)
            peak = np.maximum(peak, rim)
            state = (x/.45, y/.30, theta/3, rim/1.5)
        else:
            u = np.minimum(t/second, 1.)
            base = amp*(.5-.5*np.cos(np.pi*u))
            length = base-x
            # Nonlinear spring on a driven mount, damping to a fixed rail.
            elastic = k*length*(1+5*length**2)
            vx += dt*(elastic-damping*vx)/m
            x += dt*vx
            peak = np.maximum(peak, abs(elastic))
            state = (x/.30, vx/1.5, (base-x)/.30, elastic/16)
        if (i+1) % (total//T) == 0:
            records.append(np.stack(state, -1))
    traces = np.stack(records, -2)
    assert np.isfinite(traces).all()
    return traces.reshape(broadcast[0].shape+(len(actions), T, 4)), peak.reshape(
        broadcast[0].shape+(len(actions),))/(1.5 if domain == 'push' else 16.)


def histories(domain, split, n):
    masses, shapes, cols = parameters(domain, split, n)
    # Within each triplet the roles are target body, target environment, reference.
    rows = [0, 1, 1, 0, 2, 2]
    idx = [1, 0, 1, 2, 0, 2]
    actions = plans(domain)[[0, 3]]
    data = simulate(domain, masses[:, rows], shapes[:, rows], cols[:, idx], actions)[0]
    return data.reshape(n, 2, 3, 2, T, 4).astype('float32')


def futures(domain, split, n, dt=DT):
    physical = [x[:, 0] for x in parameters(domain, split, n)]
    trace, peak = zip(*(simulate(domain, *physical, a, dt=dt) for a in np.split(plans(domain), 2)))
    return np.stack(trace, 1).astype('float32'), np.stack(peak, 1)


def objectives(domain, trace, peak=None):
    """Three separate goals. The last uses a peak over all integration steps."""
    final = trace[..., -1, :]
    if peak is None:
        peak = np.abs(trace[..., 3]).max(-1)
    if domain == 'push':
        target = np.array([.22, 1.1])
        target = target.reshape((1,)*(final.ndim-3)+(2, 1))
        err = (final[..., 0]-target)**2
        g0 = err+.16*final[..., 1]**2+.03*final[..., 2]**2
        g1 = .30*err+(final[..., 1]+.20)**2+.09*(final[..., 2]+.33)**2
        g2 = err+.55*peak**2+.08*final[..., 1]**2
    else:
        err = (final[..., 0]-1.)**2
        g0 = err+.04*final[..., 1]**2
        g1 = (final[..., 0]-1.08)**2+.3*final[..., 1]**2
        g2 = err+.14*peak**2
    return np.stack((g0, g1, g2), -1).astype(float)


def prepare(folder, d, split, n):
    folder.mkdir(exist_ok=True, parents=True)
    file = folder/f'{d}-{split}'
    support = histories(d, split, n)
    np.save(str(file)+'-input.npy', support, allow_pickle=False)
    if split != 'test':
        future, peak = futures(d, split, n)
        np.savez(str(file)+'-out.npz', trace=future, peak=peak)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache', type=Path, required=True)
    args = parser.parse_args()
    for d in WORLDS:
        for split, n in FAMILIES.items():
            prepare(args.cache, d, split, n)
        trace, peak = futures(d, 'dev', FAMILIES['dev'])
        refined, more = futures(d, 'dev', FAMILIES['dev'], DT/2)
        c = objectives(d, trace, peak)
        best = c.argmin(2)
        print(d, 'step-halving decision agreement', np.mean(best == objectives(d, refined, more).argmin(2)))
        print('mean cost for each menu, random regret, prevalence')
        print(c.mean(0).round(3), (c.mean(2)-c.min(2)).mean(0))
        print([[np.bincount(h[:, i], minlength=4).tolist() for i in range(3)] for h in best.transpose(1,0,2)])
        print('90% quantiles', np.quantile(abs(trace), .90, axis=(0,1,2,3)))
