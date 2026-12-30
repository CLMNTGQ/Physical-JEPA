"""Find opposite-law neighbors on the off-pair measurements only."""
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import chi2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'mode_test'))
from experiment import BLOCK, KY, NOISE, SOURCE, design, integrate, source
from ident_inverse import MASS, STIFFNESS, RELAXATION

TIMES = (20, 40, 60, 100, 500)
PACKETS = (('weak', 500, 'all'),) + tuple(
    (speeds, t, domain)
    for speeds, domain in [('fast', 'all'), ('both', 'all'), ('both', 'high')]
    for t in TIMES)
SLICES = {'weak': slice(0, 1), 'fast': slice(1, 2), 'both': slice(None)}
PARAMS = ('mass_kg', 'kA_N_m', 'tauA_s', 'kB_N_m', 'tauB_s')


def originals():
    m, k, tau, _ = design()
    return np.column_stack((m, k[:, 0], tau[:, 0], k[:, 1], tau[:, 1]))


def references(m, plates, mode, switch, dt):
    body = integrate(m[:, None], 200., .16, SOURCE, mode, switch, dt)
    k, tau = plates.T
    supports = integrate(1., k[:, None], tau[:, None], SOURCE, mode, switch, dt)
    return body, supports


def traces(p, mode, switch, dt):
    b, s = references(p[:, 0], p[:, 1:].reshape(-1, 2), mode, switch, dt)
    return np.concatenate((b[:, None], s.reshape(len(b), 2, 2, 25)), axis=1)


def grid():
    k, t = np.meshgrid(STIFFNESS, RELAXATION, indexing='ij')
    return MASS, np.column_stack((k.ravel(), t.ravel()))


def view(x, speeds, ms):
    if ms not in TIMES:
        raise ValueError('Unregistered time')
    return x[..., SLICES[speeds], :ms//20]


def residual(x):
    """Orthogonal projection, one component per role and tick, in SDs."""
    a, b = SOURCE
    return (a*x[..., 1, :] - b*x[..., 0, :]) / (NOISE*np.hypot(a, b))


def detect(packet, ms):
    if packet.ndim != 4 or packet.shape[1:] != (2, 2, 25):
        raise ValueError('Expected body and exactly one support at two speeds')
    projected = residual(view(packet, 'both', ms))
    statistic = (projected**2).sum((1, 2))
    cutoff = chi2.isf(.01, 2*(ms//20))
    return statistic > cutoff, cutoff


def detector_rows(mode, means):
    for switch in (0, 1):
        packet = source(mode, switch)
        np.testing.assert_array_equal(packet, means[switch] + design()[-1])
        for ms in TIMES:
            for j, label in enumerate('AB', 1):
                hit, limit = detect(packet[:, [0, j]], ms)
                for block, flags in enumerate(np.split(hit, 2), 1):
                    yield dict(mode=mode, origin=switch, ms=ms, support=label, block=block,
                               packets=len(flags), cutoff=limit, detections=flags.sum())


def nearest(x, bank):
    """Exhaustive distances, no cancellation via Gram matrices near zero."""
    s = cdist(x.reshape(len(x), -1), bank.reshape(len(bank), -1), 'sqeuclidean')
    index = s.argmin(axis=1)
    return index, s[np.arange(len(x)), index]


def select(x, fixed, p, banks, speeds, ms, domain):
    """Choose one mass and two support pairs. No query or future input."""
    n = len(p)
    x, fixed = (view(z, speeds, ms) for z in (x, fixed))
    same, opposite = banks
    mass, plate = grid()
    min_m, min_k = (1.15, 220.) if domain == 'high' else (.55, 100.)
    best = p.copy()
    at_fixed = np.sum((x-fixed)**2, axis=(-2, -1))
    costs = dict(fixed=at_fixed, grid=np.empty_like(at_fixed), same=np.empty_like(at_fixed))
    for role, mask, params, cols in (
            (0, mass >= min_m, mass[:, None], slice(0, 1)),
            (1, plate[:, 0] >= min_k, plate, slice(1, 5))):
        sl = slice(0, 1) if role == 0 else slice(1, 3)
        samples = x[:, sl].reshape(-1, *x.shape[-2:])
        for label, bank in [('same', same), ('grid', opposite)]:
            indices, cost = nearest(samples, view(bank[role][mask], speeds, ms))
            costs[label][:, sl] = cost.reshape(n, -1)
            if label == 'grid':
                params_at_min = params[mask][indices]
                take = cost < at_fixed[:, sl].ravel()
                best[:, cols] = np.where(take[:, None], params_at_min,
                                         p[:, cols].reshape(params_at_min.shape)).reshape(n, -1)
    costs['best'] = np.minimum(costs['grid'], at_fixed)
    if np.any(best[:, 0] < min_m) or np.any(best[:, [1, 3]] < min_k):
        raise ValueError('Invalid domain')
    return best, {k: v / NOISE**2 for k, v in costs.items()}


def searches(mode, dt):
    """Freeze all neighbors before looking up the evaluation responses."""
    p = originals()
    means = [traces(p, mode, b, dt) for b in (0, 1)]
    banks = [references(*grid(), mode, b, dt) for b in (0, 1)]
    data = {}
    for origin in (0, 1):
        for speeds, ms, domain in PACKETS:
            chosen, costs = select(means[origin], means[1-origin], p,
                                   (banks[origin], banks[1-origin]), speeds, ms, domain)
            if speeds == 'both' and origin == 1:
                projection = (residual(view(means[1], speeds, ms))**2).sum(-1)
                if np.any(projection > costs['best'] + 1e-8):
                    raise AssertionError('Off candidate beats the linear-subspace floor')
                costs['projection'] = projection
            data[origin, speeds, ms, domain] = (chosen, costs)
    return means, data
