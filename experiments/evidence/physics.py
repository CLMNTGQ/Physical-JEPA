"""Law-aware controls. They know the equations and noise prior, not its realization."""
import numpy as np
from functools import lru_cache
from scipy.ndimage import map_coordinates, spline_filter
from benchmark import (random_signless, NOISE, EFFECT, inverse, resolve, shift, render,
                       spring_table, force_table, commands)


@lru_cache(maxsize=1)
def spring_output_grid():
    r, s = np.meshgrid(np.linspace(np.log(1), np.log(800), 361),
                       np.linspace(.55, 1.55, 41), indexing='ij')
    y = render('spring', np.stack((r, s), -1)).reshape(*r.shape, -1)
    return np.array([spline_filter(g) for g in y.transpose(2, 0, 1)])


@lru_cache(maxsize=1)
def platform_output_grid():
    force = np.linspace(0, 15, 15001)
    g = force[:, None, None]*np.eye(2)
    y = render('platform', g)[:, 0].reshape(len(g), 8, 2)
    return force, np.linalg.norm(y, axis=-1)


def simulate_fast(d, p):
    if d == 'spring':
        coord = np.stack((p[..., 0]*360/np.log(800), (p[..., 1]-.55)*40))
        nclip = int(((coord[0] < 0) | (coord[0] > 360) |
                     (coord[1] < 0) | (coord[1] > 40)).sum())
        y = np.stack([map_coordinates(grid, coord, order=3, prefilter=False, mode='mirror')
                      for grid in spring_output_grid()], -1)
        if nclip:
            bad = ((coord[0] < 0) | (coord[0] > 360) | (coord[1] < 0) | (coord[1] > 40))
            y[bad] = render(d, p[bad]).reshape(nclip, -1)
        return y.reshape(*p.shape[:-1], 8, 16)
    drive = commands(d) @ p.swapaxes(-1, -2)
    mag = np.linalg.norm(drive, axis=-1)
    unit = drive / mag.clip(1e-12)[..., None]
    force, path = platform_output_grid()
    v = np.stack([np.interp(mag, force, z) for z in path.T], -1)
    y = (v[..., None]*unit[..., None, :]).reshape(*mag.shape, 16)
    bad = (mag > force[-1]).any(-1)
    if bad.any():
        y[bad] = render(d, p[bad])
    return y


def physical(d, x, eq, ref, particles, seed):
    """Approximate perturb-and-invert bootstrap, shared shocks on remeasured pairs."""
    rng = np.random.default_rng(seed)
    n, _, l, _ = x.shape
    inv = inverse(d, x)
    copy = eq & (x[:, 0] == x[:, 1]).all(-1)
    particles0 = resolve(d, inv).mean(1)
    # Unknown regime. Use the same binary prior as the training distribution.
    amp = rng.integers(2, size=(n, particles))*EFFECT[d]
    u = random_signless(rng, (n, particles, 2, l))
    u[:, :, 1] = np.where(eq[:, None], u[:, :, 0], u[:, :, 1])
    if d == 'spring':
        tree, _, pinv = spring_table()
        jac = pinv[tree.query(x)[1]]
        cov = jac @ jac.swapaxes(-1, -2)
        eps = rng.standard_normal((n, particles, 2, l, 2))
        eps = (np.linalg.cholesky(cov)[:, None] @ eps[..., None])[..., 0]
    else:
        # Approximate isotropic error in recovered force by the local slope.
        force, path = force_table()
        sd = np.interp(np.linalg.norm(inv, axis=-2), force, np.gradient(force, path))
        eps = rng.standard_normal((n, particles, 2, l, 2, 2))*sd[:, None, :, :, None, :]
    sel = copy[:, None, :, None] if d == 'spring' else copy[:, None, :, None, None]
    eps[:, :, 1] = np.where(sel, eps[:, :, 0], eps[:, :, 1])
    shaky = inv[:, None]+NOISE*ref['unit']*eps
    draws = random_signless(rng, amp.shape)
    out = {'point': render(d, particles0)[:, None]}
    # Compare path disagreement with the simulated measurement-only scale.
    loc = resolve(d, inv).reshape(n, 2, -1)
    dif = np.diff(loc, axis=1)[:, 0]
    noisy = resolve(d, shaky).reshape(n, particles, 2, -1)
    null = (np.diff(noisy, axis=2)[:, :, 0]-dif[:, None])**2
    detect = (dif*dif).sum(1) > 4*null.sum(2).mean(1)
    switch = np.where(eq.all(1)[:, None], amp, EFFECT[d]*detect[:, None])
    for name, strength in [('law', amp), ('switch', switch)]:
        guess = resolve(d, shift(d, shaky, -u*strength[:, :, None, None])).mean(2)
        q = shift(d, guess, draws*strength)
        out[name] = simulate_fast(d, q)
    return out
