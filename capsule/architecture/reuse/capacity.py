"""Whole-grid capacity and direct verification of the compiled PyTorch reader."""
from itertools import product
import json

import numpy as np
import torch

from packets import ACTIONS, SIGNS, load
from evaluate import grid
from writers import average, center_supports
from opening import CompiledOpening, dictionary, groups, terms, write
from routing import mate, order
from model import CapsuleJEPA

# The pilot always keeps sign six for the body. On the support it keeps six
# when the first sign is negative, five when positive. Zero-based indices.
B, S = (-1, 4, 4), (0, 4, 5)


def projectors(x, features):
    phi = np.column_stack([np.ones(len(x))]+[x[:, m].prod(1) for m in features])
    np.testing.assert_allclose(phi.T @ phi, len(x)*np.eye(phi.shape[1]))
    return phi @ phi.T/len(x)


def packet_signs(x, rule):
    return np.stack([r[order(x.shape[1], rule, r[rule[0]] > 0)] for r in x])


def rmse(t):
    return float(np.sqrt(2*np.mean(t*t)))


def measurement(t, b, q, c):
    oracle = average(t, mate(6, B), mate(6, S))
    fixed = min(rmse(t-average(t, mate(6, (-1, a, a)), mate(6, (-1, v, v))))
                for a, v in product(range(6), repeat=2))
    quadratic, compiled = b @ t @ q, b @ t @ c
    return dict(packet=rmse(t-oracle), quadratic=rmse(t-quadratic), lifted=rmse(t-compiled),
                missing=rmse(oracle-quadratic), remainder=rmse(oracle-compiled),
                best_fixed=fixed)


def pilot():
    p = projectors(SIGNS, terms(6))
    b = projectors(packet_signs(SIGNS, B), terms(5))
    q = projectors(packet_signs(SIGNS, S), terms(5))
    c = projectors(packet_signs(SIGNS, S), dictionary(6, S))
    tables = grid(load())[0]
    rows = []
    for (r, k), outputs in tables.items():
        t = center_supports(outputs["scalar"][:, :, 0])
        t2 = p @ t @ p
        rows.append(dict(radius=r, speed=float(ACTIONS[k]), pre_projection=rmse(t-t2),
                         projected=measurement(t2, b, q, c), original=measurement(t, b, q, c)))
    pooled = {key: {metric: float(np.sqrt(np.mean([row[key][metric]**2 for row in rows])))
                    for metric in rows[0][key]} for key in ("projected", "original")}
    pooled["pre_projection"] = float(np.sqrt(np.mean([row["pre_projection"]**2 for row in rows])))
    return dict(rows=rows, pooled=pooled)


def exact_example():
    x = np.array(list(product((-1, 1), repeat=4)))
    t, u, a, b = x.T
    f = 5*(a+b)+5*t*(a-b)+6*u*(a-b)
    rule = (0, 2, 3)
    y = packet_signs(x, rule)
    z = y[:, -1]
    conditional = (f+f[mate(4, rule)])*.5
    np.testing.assert_array_equal(conditional, 10*z+6*t*u*z)
    q = projectors(y, terms(3)) @ f
    c = projectors(y, dictionary(4, rule)) @ f
    mse = lambda p: float(np.mean((f-p)**2))
    return dict(fixed=[mse((f+f[mate(4, (-1, i, i))])*.5) for i in range(4)],
                packet=mse(conditional), quadratic=mse(q), lifted=mse(c))


def two_roles(d, width, body, support, exhaustive):
    torch.manual_seed(774)
    source = CapsuleJEPA.quadratic(bits=d, rank=width).opening.double().eval()
    compiled = CompiledOpening(source, body, support)
    if exhaustive:
        signs = torch.tensor(list(product((-1., 1.), repeat=d)), dtype=torch.double)
        b = signs.repeat_interleave(len(signs), dim=0)
        s = signs.repeat((len(signs), 1))
    else:
        b, s = (torch.randint(0, 2, (256, d)).double()*2-1 for _ in range(2))
    q = torch.linspace(.24, .60, len(b), dtype=torch.double)[:, None]

    def alternatives(x, rule):
        zs = [x]
        ii = torch.arange(len(x))
        for t, a, v in groups(rule):
            jj = torch.where(x[:, t] < 0, a, v) if t >= 0 else a
            more = [z.clone() for z in zs]
            for z in more:
                z[ii, jj] *= -1
            zs.extend(more)
        return zs

    with torch.no_grad():
        y = compiled(write(b, body), write(s, support), q)
        left, right = alternatives(b, body), alternatives(s, support)
        count = len(left)*len(right)
        target = sum(source(x, z, q) for x, z in product(left, right))/count
    return dict(pairs=len(b), input_bits=d, transmitted=compiled.bits, width=width,
                evaluations_for_explicit_mean=count,
                per_role_features=[compiled.body.weight.size(1), compiled.support.weight.size(1)],
                maximum_error=float((target-y).abs().max()))


def run():
    return dict(example=exact_example(), small=two_roles(4, 5, (0, 2, 3), (2, 0, 1), True),
                large=two_roles(17, 16, (3, 10, 14), (8, 2, 15), False),
                double=two_roles(18, 16, [(0, 3, 5), (1, 7, 9)], [(2, 4, 17), (8, 10, 14)], False),
                pilot=pilot())


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
