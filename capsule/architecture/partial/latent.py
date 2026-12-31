"""Training support on a crossed observation graph and a finite packet reader.

The training loss is optional and is never used in the sealed numerical study.
Only invoke it for a justified block structure and the precise node alignment
in bridge.py. The frozen two-bit reader is a separate finite implementation.
"""
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

from bridge import DOUBLE, ENDS, OBS, S, T, bridge
from cross_seal import ARMS
from writers import CODES, block

sys.path.append(str(Path(__file__).resolve().parents[1]))
from model import unpack


def transfer(e, g, square, corner):
    """Complete an n-by-n missing latent block from its three neighbours.

    Aligned inputs E, G are (..., n, n, d). The other off-diagonal block S
    supplies only (..., n-1, n-1, d) and (..., 1, 1, d). There is no T input.
    """
    if (e.ndim < 3 or e.shape != g.shape or e.size(-2) != e.size(-3)
            or e.size(-2) < 4 or e.size(-1) < 1
            or square.shape != e[..., :-1, :-1, :].shape
            or corner.shape != e[..., -1:, -1:, :].shape
            or any(not x.is_floating_point() or not torch.isfinite(x).all()
                   for x in (e, g, square, corner))):
        raise ValueError("use aligned floating blocks, n >= 4")
    n = e.size(-2)
    offset = e.mean(-2, keepdim=True)+g.mean(-3, keepdim=True)
    v = square-offset[..., :-1, :-1, :]
    w = corner-offset[..., -1:, -1:, :]
    total = (v.sum((-3, -2), keepdim=True)-w)/(n-2)
    last_col = total-v.sum(-2, keepdim=True)
    last_row = total-v.sum(-3, keepdim=True)
    upper = torch.cat((v, last_col), -2)
    lower = torch.cat((last_row, w), -2)
    s = offset+torch.cat((upper, lower), -3)
    y = e+g
    centered = y-y.mean(-2, keepdim=True)
    return y-2*(centered-centered.mean(-3, keepdim=True))-s


class MissingBlock(nn.Module):
    """Fixed linear map from allowed future embeddings to one missing block."""
    def __init__(self, anchor=None):
        super().__init__()
        a = ARMS["chosen"] if anchor is None else list(anchor)
        if len(a) != 10:
            raise ValueError("use ten independent crossings")
        self.register_buffer("mapping", torch.tensor(bridge(a), dtype=torch.double))
        self.register_buffer("difference", torch.tensor(DOUBLE, dtype=torch.double))
        self.register_buffer("observed", torch.tensor(np.r_[OBS, S[a]], dtype=torch.long))
        self.register_buffer("held", torch.tensor(T, dtype=torch.long))

    def forward(self, observed):
        if (observed.ndim < 2 or observed.shape[-2] != 42 or not observed.is_floating_point()
                or not torch.isfinite(observed).all()):
            raise ValueError("expected 42 finite embeddings in the observed order")
        return self.mapping.to(observed) @ observed

    def _training(self, model, bodies, supports, command, observed_futures):
        """Training only. No target-block futures or downstream head are accepted.

        Existing CapsuleJEPA model, eight reference objects per side and one
        common command. The detached teacher sees only the 42 observed pairs.
        This term needs independent spread and grounding checks.
        """
        if (len(bodies) != 8 or len(supports) != 8 or command.numel() != 1
                or not torch.isfinite(command).all()
                or observed_futures.shape != (42, model.samples)):
            raise ValueError("provide one aligned observation block")
        with torch.no_grad():
            future = self(model.teacher(observed_futures))
        i = self.held.to(bodies.device)
        b, bl, _ = model._write("body", bodies)
        s, sl, _ = model._write("support", supports)
        z = model.opening(b[i//8], s[i%8], command.reshape(1, 1).expand(16, 1))
        d = self.difference.to(z)
        err = d @ (z-future)
        b_ids = i.reshape(4, 4)[:, 0]//8
        s_ids = i.reshape(4, 4)[0, :] % 8
        return torch.linalg.vector_norm(err, dim=-1).amax(), d @ future, bl[b_ids], sl[s_ids]

    def loss(self, model, bodies, supports, command, observed_futures):
        """Raw term for ablations. It can have zero gradient under collisions."""
        return self._training(model, bodies, supports, command, observed_futures)[0]

    def terms(self, model, bodies, supports, command, observed_futures, *, radius,
              tolerance, margin=1.):
        """Separate raw and necessary-separation losses. No default certainty.

        radius bounds the error of each transferred double change. This must
        include structural mismatch as well as any measurement error. When
        no bound is available, pass infinity to disable the second term.
        """
        raw, contrasts, b, s = self._training(model, bodies, supports, command, observed_futures)
        extra = separation_loss(b, s, contrasts, radius=radius, tolerance=tolerance, margin=margin)
        return {"interaction": raw, "separation": extra}


def observed_separation(model, bodies, supports, observed_futures, *, tolerance,
                        radius=0., margin=1.):
    """Use a fully observed 4 x 4 training block at one command, with no transfer.

    A zero radius refers only to the outputs of the current EMA copy, not to
    physical truth. No alignment, parity or polynomial assumption is needed.
    """
    if len(bodies) != 4 or len(supports) != 4 or observed_futures.shape != (16, model.samples):
        raise ValueError("use four objects on each side and row-major futures")
    _, b, _ = model._write("body", bodies)
    _, s, _ = model._write("support", supports)
    with torch.no_grad():
        t = model.teacher(observed_futures)
        d = torch.as_tensor(DOUBLE, device=t.device, dtype=t.dtype) @ t
    return separation_loss(b, s, d, radius=radius, tolerance=tolerance, margin=margin)


def bit_margin(first, second, margin=1.):
    """Minimum squared hinge over bits and orientations with a hard tie break."""
    if (first.ndim != 1 or not first.numel() or first.shape != second.shape
            or not np.isfinite(margin) or margin <= 0):
        raise ValueError("two aligned nonempty logit vectors and a positive margin required")
    x = torch.cat((first, -first))
    y = torch.cat((second, -second))
    cost = ((margin-x).relu().square()+(margin+y).relu().square())/2
    # Deliberately keep ONE branch. Averaging equal opposite subgradients
    # at a collision can exactly erase the intended update.
    return cost[cost.detach().argmin()]


def separation_loss(body, support, contrasts, *, radius, tolerance, margin=1.):
    """One strongest separated interaction on a four-by-four target block.

    A known interaction norm above tolerance forces distinguishability of
    both pairs. This is a necessary condition, not a sufficient code design.
    """
    if (body.ndim != 2 or support.ndim != 2 or body.shape[0] != 4 or support.shape[0] != 4
            or contrasts.ndim != 2 or contrasts.shape[0] != 36 or not np.isfinite(tolerance)
            or tolerance < 0 or not torch.isfinite(contrasts).all()):
        raise ValueError("one finite four-by-four interaction block and nonnegative tolerance")
    with torch.no_grad():
        width = torch.as_tensor(radius, dtype=contrasts.dtype, device=contrasts.device)
        if width.shape not in ((), (36,)) or width.isnan().any() or (width < 0).any():
            raise ValueError("one nonnegative radius per interaction or a common radius")
        lower = torch.linalg.vector_norm(contrasts, dim=-1)-width
        k = int(lower.argmax())
        if lower[k] <= tolerance:
            return (body.sum()+support.sum())*0.
    a, b = ENDS[k//6]
    c, d = ENDS[k%6]
    return bit_margin(body[a], body[b], margin)+bit_margin(support[c], support[d], margin)


class PacketOpening(nn.Module):
    """Finite evaluation on one fitted table. No identity input to forward()."""
    def __init__(self, center, policy):
        super().__init__()
        f = np.asarray(center, dtype=float)
        if (f.ndim != 4 or f.shape[:3] != (3, 8, 8) or f.shape[-1] == 0
                or not np.isfinite(f).all() or len(policy) != 2 or
                any(not isinstance(i, (int, np.integer)) or i < 0 or i >= len(CODES) for i in policy)):
            raise ValueError("invalid center or codes")
        self.register_buffer("codes", torch.tensor(CODES[list(policy)], dtype=torch.uint8))
        self.register_buffer("table", torch.tensor(block(f, policy), dtype=torch.double))

    def seal(self, role, inputs):
        if (role not in ("body", "support") or inputs.ndim != 2 or inputs.shape[1] != 3
                or not (inputs.abs() == 1).all()):
            raise ValueError("one role's three signs required")
        d = (inputs > 0).long()
        index = d[:, 0]*4+d[:, 1]*2+d[:, 2]
        return self.codes[int(role == "support"), index, None]

    def forward(self, body, support, command):
        if (body.shape != support.shape or command.shape != (len(body), 1)
                or not torch.isfinite(command).all() or (command.abs() > 1).any()):
            raise ValueError("aligned packets and normalized commands required")
        unpack(body, 2)
        unpack(support, 2)
        q = command.to(self.table)
        w = torch.cat(((-q).relu(), 1-q.abs(), q.relu()), 1)
        z = self.table[:, body[:, 0].long(), support[:, 0].long()]
        return torch.einsum("nk,knd->nd", w, z)
