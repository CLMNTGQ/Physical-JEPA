"""Evaluation only. The targets and goals below never enter any forecast."""
import numpy as np
from scipy.special import expit
from scipy.spatial.distance import cdist
from contact_data import NOISE, fixed, embed, contrasts
from action_pilot import posterior_fraction


def square(a):
    return np.square(a).mean((-1, -2))


def average(x, prob):
    return (x*prob[:, :, None, None]).sum(1)


def energy(z, weights, truth):
    """Joint latent action contrasts. Exact discrete control, stratified U for nets."""
    n, s = z.shape[:2]
    z = contrasts(z).reshape(n, s, 14)/np.sqrt(14.)
    t = contrasts(truth).reshape(n, 2, 14)/np.sqrt(14.)
    # First term for each of the two targets.
    obs = np.stack([(np.linalg.norm(z-y[:, None], axis=-1)*weights).sum(1)
                    for y in t.transpose(1, 0, 2)], 1)
    if s == 2:
        diversity = weights.prod(1)*np.linalg.norm(z[:, 0]-z[:, 1], axis=1)
    else:
        # Draws stratified across two equal mixture components. Remove diagonal
        # and correct its weight within each component only.
        assert s == 32
        h = s//2
        w = np.full((s, s), .5/s**2)
        w[:h, :h] *= h/(h-1.)
        w[h:, h:] *= h/(h-1.)
        np.fill_diagonal(w, 0.)
        assert np.isclose(w.sum(), .5)
        diversity = np.array([(cdist(a, a)*w).sum() for a in z])
    return obs-diversity[:, None]


def cell_scores(pred, z, weights, target, goal):
    """Score one H, both R. Only the evaluator knows the two alternatives."""
    assert np.allclose(weights.sum(1), 1.) and (weights >= 0).all()
    truth = embed(target, fixed())
    raw_err = square(average(pred, weights)[:, None]-target)
    lat_err = square(average(z, weights)[:, None]-truth)
    scores = energy(z, weights, truth)
    loss = square(pred-target[:, :1])-square(pred-target[:, 1:])
    pc = (weights*((loss > 0)+.5*(loss == 0))).sum(1)
    # Choose the least expected physical cost, not the cost at the mean.
    estimated = ((pred-goal[:, None, None])**2).mean(-1)
    action = (estimated*weights[..., None]).sum(1).argmin(-1)
    actual = ((target-goal[:, None, None])**2).mean(-1)
    regret = actual[np.arange(len(action)), :, action]-actual.min(2)
    return dict(raw=raw_err, latent=lat_err, energy=scores, regret=regret,
                brier=(pc[:, None]-np.arange(2))**2, pC=np.repeat(pc[:, None], 2, axis=1))


def integrate(cells, q):
    """Exact balanced design. First index is H, columns are R=A or R=C."""
    mix = np.array([[q, 1-q], [1-q, q]])/2
    values = {k: (np.stack([t[k] for t in cells], axis=1)*mix).sum((1, 2)) for k in cells[0]}
    p = np.column_stack([t['pC'][:, 0] for t in cells])
    values['mass_error_sq'] = ((p-np.array([1-q, q]))**2).mean(1)
    values['pC_fastA'] = p[:, 0]
    values['pC_fastC'] = p[:, 1]
    return values


def floor(truth):
    return dict(raw=square(truth[:, 0]-truth[:, 1])/4,
                latent=square((truth[:, 0]-truth[:, 1]) @ fixed()['w'])/4)


def bound(memories, clean, target, q, sigma):
    """Exact floor under known family + both templates. Direct mixture check."""
    distances = np.stack([m.positions.reshape(len(target), -1) for m in clean], 1)
    delta = distances[:, 1]-distances[:, 0]
    margin = np.linalg.norm(delta, axis=1)
    if sigma:
        d = margin/sigma
        noise = posterior_fraction(d)
    else:
        noise = (margin == 0).astype(float)
    factor = 4*q*(1.-q)+(2*q-1.)**2*noise
    D = floor(target)
    result = {k: v*factor for k, v in D.items()}
    risk, var, blind = [], [], []
    for h, m in enumerate(memories):
        if sigma:
            x = m.positions.reshape(len(target), -1)
            w = expit(((x-distances.mean(1))*delta).sum(1)/sigma**2)
        else:
            w = np.full(len(target), h, dtype=float)
        p = 1.-q+(2*q-1.)*w
        risk.append(4*((p**2)*(q if h == 0 else 1.-q)+(1.-p)**2*(q if h == 1 else 1.-q)))
        var.append(4*p*(1.-p))
        blind.append(4*(p-.5)**2)
    # This identity holds pointwise. Empirical squared losses need not equal
    # their population expectations with one Gaussian vector per family.
    assert np.allclose(np.array(var)+np.array(blind), 1.)
    return result, dict(min_separation=margin.min(),
                        oracle_mse_fraction=np.mean(risk), posterior_fraction=np.mean(var),
                        integral_fraction=factor.mean(), blind_excess_fraction=np.mean(blind))
