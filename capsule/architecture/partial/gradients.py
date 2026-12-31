"""Retrospective initialization diagnostic. No updates and no physical data.

Compare gradients on exactly the same largest teacher interaction. Use
synthetic inputs with independent normal entries. They have no physics.
"""
import json

import torch

from latent import DOUBLE, ENDS, observed_separation
from model import CapsuleJEPA

SEEDS = range(17001, 17065)


def one(seed, bits):
    torch.manual_seed(seed)
    m = CapsuleJEPA.quadratic(bits=bits, rank=min(bits, 16), latent=16).double()
    b, s = [torch.randn(4, 2, 25, dtype=torch.double) for _ in range(2)]
    y = torch.randn(16, 25, dtype=torch.double)
    v = torch.as_tensor(DOUBLE)
    with torch.no_grad():
        target = v @ m.teacher(y)
        k = int(torch.linalg.vector_norm(target, dim=-1).argmax())
    x, _, _ = m._write("body", b)
    z, _, _ = m._write("support", s)
    i, j = ENDS[k//6]
    u, w = ENDS[k%6]
    collision = [bool(torch.equal(x[i], x[j])), bool(torch.equal(z[u], z[w]))]
    pred = m.opening(x.repeat_interleave(4, dim=0), z.repeat(4, 1),
                     torch.full((16, 1), .25, dtype=torch.double))
    raw = ((v[k] @ pred)-target[k]).square().sum()
    penalty = observed_separation(m, b, s, y, tolerance=0.)
    arms = {}
    for key, loss in (("raw", raw), ("with_margin", raw+penalty)):
        m.zero_grad(set_to_none=True)
        loss.backward(retain_graph=key == "raw")
        arms[key] = [float(m.heads[r].weight.grad.norm()) for r in ("body", "support")]
    return dict(seed=seed, collision=collision, **arms)


def run():
    output = {}
    for bits in (5, 16):
        rows = [one(k, bits) for k in SEEDS]
        counts = dict(cases=len(rows), collision=sum(any(r["collision"]) for r in rows),
                      both=sum(all(r["collision"]) for r in rows))
        for arm in ("raw", "with_margin"):
            counts[arm] = sum(min(r[arm]) <= 1e-10 for r in rows)
        output[str(bits)] = dict(counts=counts, rows=rows)
    return output


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
