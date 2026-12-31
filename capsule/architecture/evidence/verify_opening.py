"""Independent enumeration of scalar extrema for 16-bit packets and frozen responses."""
from itertools import product
import json

import numpy as np
import torch

from bounds import CompletionOpening
from design import COMMANDS, Z, panel
from frozen import HERE, archive, assignment_table, cells, contrast_cells, packet
from model import CapsuleJEPA
from opening import write


def expand_original(signs, rules):
    """Enumerate directly in the original signs, independently of packet inversion."""
    states = []
    ii = torch.arange(len(signs))
    for omitted in product((-1., 1.), repeat=len(rules)):
        x = signs.clone()
        for (t, a, b), s in zip(rules, omitted):
            drop = torch.where(x[:, t] > 0, b, a) if t >= 0 else a
            x[ii, drop] = s
        states.append(x)
    return torch.stack(states, dim=1)


@torch.no_grad()
def direct(source, projection, inputs, rules, q, double):
    choices = [expand_original(x, r) for x, r in zip(inputs, rules)]
    k = choices[0].size(1)
    n = len(q)
    def table(a, b):
        left = a[:, :, None].expand(-1, -1, k, -1).flatten(0, 2)
        right = b[:, None, :].expand(-1, k, -1, -1).flatten(0, 2)
        z = source(left, right, q.repeat_interleave(k*k, dim=0)) @ projection
        return z.reshape(n, k, k)
    ab, ac = table(choices[0], choices[1]), table(choices[0], choices[2])
    if double:
        db, dc = table(choices[3], choices[1]), table(choices[3], choices[2])
        out = torch.stack([ab[:, i, j]-ac[:, i, l]-db[:, m, j]+dc[:, m, l]
                           for i, j, l, m in product(range(k), repeat=4)])
    else:
        out = torch.stack([ab[:, i, j]-ac[:, i, l] for i, j, l in product(range(k), repeat=3)])
    return out.amin(0), out.amax(0)


def one_check(k, n=128):
    torch.manual_seed(17830+k)
    r = [(3, 10, 14), (0, 5, 12)][:k]
    s = [(8, 2, 15), (1, 4, 17)][:k]
    d = 16+k
    source = CapsuleJEPA.quadratic(bits=d, rank=16).opening.double().eval()
    v = torch.randn(source.latent, dtype=torch.float64)
    v /= v.norm()
    model = CompletionOpening(source, r, s, v)
    q = torch.linspace(-1., 1., n, dtype=torch.float64)[:, None]
    signs = [torch.randint(2, (n, d)).double()*2-1 for _ in range(4)]
    rules = [r, s, s, r]
    messages = [write(x, policy) for x, policy in zip(signs, rules)]
    if not all(m.shape == (n, 2) for m in messages):
        raise ValueError("unexpected packet size")
    result = {}
    for double in (False, True):
        pred = model(*messages[:3], q, messages[3] if double else None)
        lo, hi = direct(source, v, signs, rules, q, double)
        error = torch.max(torch.abs(torch.stack([lo-pred.lower, hi-pred.upper])))
        if error > 1e-10:
            raise AssertionError("incorrect range")
        result["double" if double else "signed"] = dict(queries=n, max_endpoint_error=float(error),
            assignments_per_query=(2**k)**(4 if double else 3))
    return result


def frozen_check():
    params = archive(HERE.parents[1]/"shared.npz")
    z, score = packet(Z), panel()["score"]
    worst, count = 0., 0
    for q in COMMANDS:
        table = cells(params, 1., z[score[:, 0]], z[score[:, 1]], q)
        for double in (False, True):
            parts = contrast_cells(table, double)
            rows = np.linspace(0, len(parts[0])-1, 64, dtype=int)
            for i in rows:
                a, b = parts[0][i], parts[1][i]
                case = []
                if double:
                    c, d = parts[2][i], parts[3][i]
                    for u, v, j, k in product((0, 1), repeat=4):
                        case.append(a[u, j]-c[v, j]-b[u, k]+d[v, k])
                else:
                    for u, j, k in product((0, 1), repeat=3):
                        case.append(a[u, j]-b[u, k])
                ref = assignment_table(*(p[i:i+1] for p in parts))
                worst = max(worst, abs(min(case)-ref.min()), abs(max(case)-ref.max()))
                count += 1
    return dict(cases=count, max_endpoint_error=float(worst))


if __name__ == "__main__":
    print(json.dumps(dict(one=one_check(1), two=one_check(2), pilot=frozen_check()), indent=2))
