"""One matched intervention study using the existing CapsuleJEPA weights and API."""
from pathlib import Path
import sys

import numpy as np
import torch

from fixture import D, QUERY, TRAIN
from target import diagnostics, effective_rank, fit_readout, projector, repair

ROOT = Path(__file__).resolve().parents[1]
sys.path.extend([str(ROOT), str(ROOT/"partial")])
from latent import DOUBLE, ENDS, bit_margin, separation_loss
from model import CapsuleJEPA, spread

STEPS = 168
ARMS = {
    "direct_edge": ("direct", "edge", None),
    "ema_edge": ("ema", "edge", None),
    "signed": ("direct", "signed", None),
    **{t+suffix: (t, "paired", margin)
       for t in ("direct", "fixed", "ema", "project_fixed", "project_ema")
       for suffix, margin in (("", None), ("_margin", "selected"))},
    "ema_generic": ("ema", "paired", "generic"),
    "project_ema_generic": ("project_ema", "paired", "generic"),
    "identity_ema_margin": ("identity_ema", "paired", "selected"),
}
PRIMARY = "project_ema_margin"
DIFF = torch.as_tensor(DOUBLE)


def model_for(seed, bits):
    torch.manual_seed(100000+10*seed+bits)
    return CapsuleJEPA.quadratic(bits=bits, rank=5, latent=D, samples=D).double()


class Batch:
    def __init__(self, panel):
        self.body, self.support = map(torch.as_tensor, (panel.bodies, panel.supports))
        self.edges = torch.as_tensor(panel.observed)
        self.query = torch.as_tensor(panel.query)
        self.y = torch.as_tensor(panel.y)
        self.p = projector(self.edges)
        self.commands = torch.as_tensor(TRAIN[:, None])
        if (len(torch.unique(self.body, dim=0)) < len(self.body)
                or len(torch.unique(self.support, dim=0)) < len(self.support)):
            raise ValueError("ambiguous histories")
        self.block_ids = self.edges.view(-1, 4, 4, 2)
        for group in self.block_ids:
            if ((group[:, :, 0] != group[:, :1, 0]).any() or
                    (group[:, :, 1] != group[:1, :, 1]).any()):
                raise ValueError("require row-major training rectangles")


@torch.no_grad()
def raw_teacher(model, batch):
    z = model.teacher(batch.y)
    offset = z.mean((0, 1))
    scale = (z-offset).square().mean().sqrt()
    if not scale > 1e-12:
        raise ValueError("constant target")
    return (z-offset)/scale, offset, scale


@torch.no_grad()
def targets(model, batch, kind):
    if kind == "direct":
        return batch.y
    raw = raw_teacher(model, batch)[0]
    if kind.startswith(("identity_", "project_")):
        return repair(batch.y, raw, batch.p, identity=kind.startswith("identity"))[0]
    return raw


def forward_train(model, batch):
    # Expand once per object and evaluate K only three times.
    b, blogits, bx = model._write("body", batch.body)
    s, slogits, sx = model._write("support", batch.support)
    h = model.opening
    w = h.features+1
    k = h.kernel(batch.commands).reshape(len(TRAIN), w*w, D)
    i, j = batch.edges.T
    left, right = h.expand("body", b)[i], h.expand("support", s)[j]
    basis = (left[..., None]*right[:, None, :]).flatten(1)
    pred = basis @ k
    reg = (spread(bx.flatten(0, 1))+spread(sx.flatten(0, 1))
           +spread(blogits)+spread(slogits))/4
    return pred, reg, blogits, slogits


def extra(batch, target, b, s, step, mode):
    k = step % 21
    z = target.reshape(21, 16, D)[k]
    block = batch.block_ids[k % 7]
    left = b[block[:, 0, 0]]
    right = s[block[0, :, 1]]
    if mode == "selected":
        return separation_loss(left, right, DIFF @ z, tolerance=.1, radius=0.)
    if mode != "generic":
        raise ValueError(mode)
    row, col = divmod((step//21+7*k) % 36, 6)
    return (bit_margin(*left[ENDS[row]].unbind())+
            bit_margin(*right[ENDS[col]].unbind()))


@torch.no_grad()
def describe(y, z, p):
    metrics = diagnostics(y, z, p)
    changes = DIFF @ z.reshape(-1, 16, D)
    metrics.update(rank=effective_rank(z),
                   above=float((changes.norm(dim=-1) > .1).double().mean()),
                   read_rmse=float((p @ (z @ fit_readout(y, z, p)-y))
                                   .square().sum(-1).mean().sqrt()))
    return metrics


def train(batch, seed, bits, arm):
    kind, objective, intervention = ARMS[arm]
    m = model_for(seed, bits)
    opt = torch.optim.Adam((p for p in m.parameters() if p.requires_grad), lr=.003)
    initial = describe(batch.y, targets(m, batch, kind), batch.p)
    for step in range(STEPS):
        opt.zero_grad(set_to_none=True)
        target = targets(m, batch, kind)
        pred, regularize, b, s = forward_train(m, batch)
        err = pred-target
        loss = .05*regularize
        if objective != "signed":
            loss = loss+err.square().mean()
        if objective != "edge":
            loss = loss+(batch.p @ err).square().mean()
        if intervention:
            loss = loss+.05*extra(batch, target, b, s, step, intervention)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 5., error_if_nonfinite=True)
        opt.step()
        if kind.endswith("ema"):
            m.update_teacher(.98)
    m.eval()
    return m, initial


@torch.no_grad()
def outputs(model, batch, bits, arm):
    kind = ARMS[arm][0]
    y, p = batch.y, batch.p
    goal = targets(model, batch, kind)
    primary = fit_readout(y, goal, p)
    b = model.seal("body", batch.body)
    s = model.seal("support", batch.support)

    def packet_predict(edges, commands):
        i, j = edges.T
        return torch.stack([model.predict(b[i], s[j], torch.full((len(i), 1), q,
                            dtype=y.dtype)) for q in commands])

    seen = packet_predict(batch.edges, TRAIN)
    torch.testing.assert_close(seen, forward_train(model, batch)[0], rtol=1e-10, atol=1e-10)
    fitted = fit_readout(y, seen, p)
    pred = packet_predict(batch.query, QUERY)
    payload = dict(body=b, support=s, forecast=pred @ primary, refit=pred @ fitted)
    # Evaluation-only teacher parameters. They never enter packet prediction.
    if kind != "direct":
        raw, shift, scale = raw_teacher(model, batch)
        payload.update(raw_offset=shift, raw_scale=scale,
                       raw_reader=fit_readout(y, raw, p),
                       **{"raw_"+k:v for k, v in model.teacher.state_dict().items()})
    count = sum(v.numel() for v in model.parameters() if v.requires_grad)
    return ({k:v.numpy() for k, v in payload.items()}, describe(y, goal, p),
            dict(params=count, bytes=8*(count+primary.numel()),
                 teacher_bytes=8*sum(v.numel() for v in model.teacher.parameters()),
                 packet_bytes=(bits+7)//8))
