"""Local binary cuts, response scoring and constrained finite dictionaries."""
from itertools import product

import numpy as np

from panel import NOISE, HELD, Panel, Study, TRAIN, history, noise, response, split
from learn import Batch, fit, kernel, normalized, repeat_metrics, slopes
from allocation import exact, membership
from metric_path import Bank, distance


SEEDS2 = tuple(range(35101, 35107))
PANELS = tuple(product(SEEDS2, HELD, NOISE))
TEACHERS = ("unpaired", "ema", "stable")
SELECT = ("mean", "cross", "frozen", *TEACHERS)
METHODS = ("local", "metric", *SELECT, "fixed_bit", "both")
PAIRS = tuple(product(range(2), repeat=2))


def population(seed):
    rng = np.random.default_rng(seed)
    raw = np.zeros((2, 12, 4))
    raw[:, :, :2] = rng.uniform(-1, 1, (2, 12, 2))
    for role in raw:
        overlap = rng.integers(3)
        for group in range(3):
            i, j = 4*group+rng.permutation(4)[:2]
            role[i, 3] = 1.
            role[i if group == overlap else j, 2] = 1.
    return raw


def clear_decoy(x):
    z = x.copy()
    z[..., 2] = 0.
    return z


def rotation(seed, n):
    q = np.linalg.qr(np.random.default_rng(seed+50000+n).normal(size=(n, n)))[0]
    q[:, 0] *= np.linalg.det(q)
    return q


def evidence(job):
    seed, layout, mode = job
    x = population(seed)
    h = clear_decoy(x)
    edges, query = split(layout)
    views = response(seed, h, edges, TRAIN)[None]+noise(seed, h, edges, mode)
    decoy = np.random.default_rng(seed+60000).choice([-1., 1.], size=(2, 3))
    if mode == "shared":
        decoy[1] = decoy[0]
    i, j = edges.T
    views[..., 6] += 2.8*decoy[..., None]*(x[0, i, 2]*x[1, j, 2])
    views = views @ rotation(seed, 8)
    q = rotation(seed, 4)
    a, b = x @ q
    obs = Panel(history(a), history(b), edges, query, views.mean(0), 1., np.zeros(8))
    return Study(obs, views, population(seed+9000) @ q)


def affine_cuts(x):
    """Find all affine binary labels, identifying complements."""
    n = len(x)
    if n > 12 or n < 2:
        raise ValueError("finite populations of at most twelve required")
    design = np.column_stack((np.ones(n), x))
    if np.linalg.matrix_rank(design) < design.shape[1]:
        raise ValueError("nonidentifiable cut direction")
    candidates = membership(n)[2::2]  # mask excludes index zero and the empty set
    coef = np.linalg.pinv(design) @ candidates.T
    good = abs(design @ coef-candidates.T).max(0) <= 1e-8
    return coef[:, good].T


def labels(x, cuts):
    return x @ cuts[:, 1:].T+cuts[:, 0] >= .5


def cut_scores(kernels, cuts):
    a, b = [v[:, 1:]/np.linalg.norm(v[:, 1:], axis=1, keepdims=True) for v in cuts]
    mixed = kernels.reshape(2, 3, 5, 5, 8)[:, :, 1:, 1:, :]
    z = np.einsum("ui,rqijd,vj->ruvqd", a, mixed, b)
    return (z.mean(0)**2).sum((2, 3)).ravel(), (z[0]*z[1]).sum((2, 3)).ravel()


def pure_centers(bank, cuts):
    """Exact minimum within-class distortion with a flexible code budget."""
    flag = labels(bank.x, cuts)
    allowed = np.ones(len(bank.mass), dtype=bool)
    sets = membership(len(flag))
    for col in flag.T:
        count = sets @ col
        allowed &= (count == 0) | (count == bank.mass)
    feasible = allowed[bank.options].all(1)
    if not feasible.any():
        raise ValueError("too few codes for this partition")
    return bank.get(bank.winner(np.where(feasible, bank.base, np.inf)))


def fixed_centers(x, cut):
    flag = labels(x, cut)[:, 0]
    slots = []
    for side in (False, True):
        group = x[flag == side]
        centers, _ = exact(group, np.eye(x.shape[1]), min(4, len(group)))
        # Duplicate the last centroid to fill the unused high slot.
        slots.append(centers[np.minimum(np.arange(4), len(centers)-1)])
    return np.concatenate(slots)


def route(x, centers, cuts):
    permitted = (labels(x, cuts)[:, None] == labels(centers, cuts)[None]).all(-1)
    if not permitted.any(1).all():
        raise ValueError("unrepresented class")
    d = distance(x, centers, np.eye(x.shape[1]))
    return np.where(permitted, d, np.inf).argmin(1).astype(np.uint8)


def prepare(study, seed):
    """No clean labels or fresh objects enter any fit."""
    import torch

    p = study.data
    x = np.stack((p.bodies[:, 0, :4], p.supports[:, 0, :4]))
    cutset = [affine_cuts(a) for a in x]
    if any(len(z) != 2 for z in cutset):
        raise ValueError("ambiguous training cuts")
    cuts = np.stack(cutset)
    score = {}
    raw = kernel(x, p.observed, study.repeats)
    score["mean"], score["cross"] = cut_scores(raw, cuts)
    batch = Batch(p)
    views = torch.as_tensor(study.repeats)
    for name in ("frozen", *TEACHERS):
        z, _, _ = fit(batch, views, seed, name)
        score[name] = cut_scores(kernel(x, p.observed, z), cuts)[1]
    metrics = []
    for role, local in zip(("body", "support"), x):
        ab = [slopes(local, p.observed, z, role) for z in study.repeats]
        metrics.append(normalized(repeat_metrics(*ab)[2]))
    total = np.stack([score[n] for n in SELECT])
    reader = kernel(x, p.observed, p.y)
    return x, cuts, total, np.stack(metrics), reader


def compile_all(study, seed):
    from freeze import opening, read

    x, cuts, scores, metrics, reader = prepare(study, seed)
    population_x = np.stack((x, study.fresh))
    banks = [Bank(z) for z in x]
    choices = dict(zip(SELECT, scores.argmax(1)))
    assignments = {}
    for role, bank in enumerate(banks):
        for kind in ("local", "metric", "pure0", "pure1", "bit0", "bit1", "both"):
            if kind in ("local", "metric"):
                g = np.eye(4) if kind == "local" else metrics[role]
                assignment = bank.codes(g, study.fresh[role])
            else:
                c = cuts[role] if kind == "both" else cuts[role, [int(kind[-1])]]
                if kind.startswith("bit"):
                    centers = fixed_centers(bank.x, c)
                else:
                    centers = pure_centers(bank, c)
                packets = np.stack([route(z, centers, c) for z in population_x[:, role]])
                assignment = centers, packets
            assignments[role, kind] = assignment

    all_centers, all_packets, predictions = [], [], []
    names = (*METHODS, *[str(n) for n in range(4)])
    for name in names:
        if name in ("local", "metric", "both"):
            pair = (name, name)
        else:
            index = (choices["cross"] if name == "fixed_bit" else
                     int(name) if name.isdigit() else choices[name])
            prefix = "bit" if name == "fixed_bit" else "pure"
            pair = [prefix+str(k) for k in PAIRS[index]]
        result = [assignments[r, kind] for r, kind in enumerate(pair)]
        c, p = [np.stack(s) for s in zip(*result)]
        all_centers.append(c)
        all_packets.append(p)
        predictions.append(opening(c, p, study.data.query, reader))
    full = [read(a, b, study.data.query, reader) for a, b in population_x]
    return dict(local=population_x, measurements=study.repeats, scores=scores, cuts=cuts,
                edges=study.data.query, kernel=reader, metrics=metrics, centers=np.stack(all_centers),
                codes=np.stack(all_packets), pred=np.stack(predictions), unpacked=np.stack(full))
