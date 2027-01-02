"""Training targets and deployed three-bit packets for the composition study."""
from itertools import combinations
from pathlib import Path
import sys

import torch
from torch import nn

from writer import BASIS, integers

sys.path.append(str(Path(__file__).resolve().parents[1]))
from model import pack, unpack


def centered(y):
    """A complete two-role grid at a common command. Features on the last axis."""
    if y.ndim != 3 or min(y.shape[:2]) < 2 or not torch.isfinite(y).all():
        raise ValueError("one finite complete grid required")
    z = y-y.mean(1, keepdim=True)
    return z-z.mean(0, keepdim=True)


@torch.no_grad()
def target(teacher, y, anchor, mode):
    """Training only. The caller supplies a pointwise, deterministic EMA teacher.

    The tangent uses forward mode AD under no_grad. No differentiation through
    the target or mixing of object pairs is allowed at deployment.
    """
    if anchor.shape != y.shape[-1:] or not torch.isfinite(anchor).all():
        raise ValueError("one shared finite reference per grid")
    if teacher.training:
        raise ValueError("use the detached evaluation copy of the teacher")
    mixed = centered(y)
    if mode == "post":
        return centered(teacher(y)).detach()
    if mode == "pre":
        return centered(teacher(anchor+mixed)).detach()
    if mode == "tangent":
        # A separate base row per direction avoids computing a dense Jacobian.
        base = anchor.expand_as(mixed).contiguous()
        _, result = torch.func.jvp(teacher, (base,), (mixed,))
        return result.detach()
    raise ValueError("unknown target order")


def interaction_loss(prediction, teacher, response, anchor, mode="tangent"):
    """Differentiable online loss. Never change the existing per-edge loss here."""
    value = target(teacher, response, anchor, mode)
    if prediction.shape != value.shape:
        raise ValueError("dimension mismatch")
    return (centered(prediction)-value).square().mean()


class ComposedCapsule(nn.Module):
    """Frozen deployment from the selected masks and fitted command coefficients.

    The stored mask index selects a triple from the public 420-entry dictionary.
    Inputs are four bits per local object, in most-significant-first order.
    """

    def __init__(self, selection, kernel):
        super().__init__()
        ids = integers(selection, len(BASIS))
        k = torch.as_tensor(kernel, dtype=torch.float64)
        if ids.shape != (2,) or k.shape[:3] != (3, 3, 3) or k.ndim != 4 or not torch.isfinite(k).all():
            raise ValueError("two local choices and three finite bilinear matrices required")
        self.register_buffer("indices", torch.tensor(ids, dtype=torch.int16))
        self.register_buffer("kernel", k.detach().clone())
        # Derived from the indices. Can be computed at model load.
        self.register_buffer("masks", torch.tensor(BASIS[ids], dtype=torch.uint8),
                             persistent=False)

    def _load_from_state_dict(self, *args, **kwargs):
        super()._load_from_state_dict(*args, **kwargs)
        ids = integers(self.indices.cpu().numpy(), len(BASIS))
        self.masks.copy_(torch.as_tensor(BASIS[ids], dtype=torch.uint8))

    @torch.no_grad()
    def seal(self, role, readings):
        if role not in ("body", "support"):
            raise ValueError("invalid role")
        if (readings.is_complex() or readings.ndim != 2 or readings.shape[-1] != 4
                or not torch.all((readings == 0) | (readings == 1))):
            raise ValueError("four binary channels required")
        shift = torch.arange(3, -1, -1, device=readings.device)
        matrix = (self.masks[int(role == "support")][:, None].long() >> shift) & 1
        z = (readings.long() @ matrix.T) % 2
        return pack(2*z-1)

    @torch.no_grad()
    def predict(self, body_bytes, support_bytes, command):
        n = len(body_bytes)
        if (command.shape != (n, 1) or len(support_bytes) != n
                or not torch.isfinite(command).all() or (command.abs() > 1).any()):
            raise ValueError("one command per paired row in [-1,1]")
        x, u = [(unpack(a, 3).to(self.kernel)+1)/2 for a in (body_bytes, support_bytes)]
        q = command.to(self.kernel)
        weights = torch.cat(((-q).relu(), 1-q.abs(), q.relu()), 1)
        return torch.einsum("ni,nk,kijd,nj->nd", x, weights, self.kernel, u)


SUBSETS = tuple(s for k in (1, 2, 3) for s in combinations(range(3), k))


def lift(signs):
    return torch.stack([signs[..., list(s)].prod(-1) for s in SUBSETS], -1)


class ProductOpening(nn.Module):
    """Fixed command. Expand each three-bit packet locally, then multiply.

    Requires a response of the form g(b + sum_i s_i*t_i*v_i) with independent
    sign axes and uniform centering over all classes. The bit order must match
    the direction order. No reference history or teacher is kept at deployment.
    """

    def __init__(self, coefficients, modes):
        super().__init__()
        self.register_buffer("coefficients", coefficients.detach().clone())
        self.register_buffer("modes", modes.to(torch.uint8).detach().clone())

    @classmethod
    @torch.no_grad()
    def compile(cls, teacher, anchor, directions, width=7):
        if (teacher.training or width not in range(1, 8) or anchor.ndim != 1
                or directions.shape != (3, len(anchor))):
            raise ValueError("fixed teacher, three directions and width 1 through 7 required")
        p = torch.arange(8, device=anchor.device, dtype=torch.uint8).reshape(-1, 1)
        z = unpack(p, 3).to(anchor)
        futures = teacher(anchor+z@directions)
        if futures.ndim != 2 or not torch.isfinite(futures).all():
            raise ValueError("finite vector responses expected")
        coeff = lift(z).T@futures/8
        order = torch.argsort(coeff.square().sum(1), descending=True, stable=True)[:width]
        return cls(coeff[order], order)

    def forward(self, body, support):
        if body.shape != support.shape:
            raise ValueError("paired packets required")
        mode = self.modes.long()
        x, u = [lift(unpack(p, 3).to(self.coefficients))[:, mode] for p in (body, support)]
        return (x*u)@self.coefficients

    def residual_curve(self):
        if len(self.modes) != 7:
            raise ValueError("all seven coefficients needed")
        values = self.coefficients.square().sum(1)
        if values.sum() == 0:
            return torch.zeros_like(values)
        # Exclude the current and all larger coefficients at each step.
        tail = torch.cat((values[1:].flip(0).cumsum(0).flip(0), values.new_zeros(1)))
        return torch.sqrt(tail/values.sum())
