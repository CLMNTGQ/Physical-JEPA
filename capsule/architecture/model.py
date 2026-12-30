"""Independent finite messages and a command-conditioned latent predictor.

Only seal() and predict() are needed at inference. One training batch is one
command on a graph of unique objects. No solver, object ID lookup or task reader.
"""
from copy import deepcopy
from itertools import combinations

import torch
from torch import nn


def hard_bits(logits):
    """Signed forward values, straight-through gradient through tanh."""
    soft = logits.tanh()
    signs = torch.where(logits >= 0, 1., -1.).to(logits)
    return signs + (soft - soft.detach())


def pack(signs):
    """Batch of signed bits to bytes, low bit first. Unused high bits are zero."""
    if signs.ndim != 2 or not torch.all(signs.abs() == 1):
        raise ValueError("expected a signed bit matrix")
    positive = nn.functional.pad((signs > 0).long(), (0, -signs.size(1) % 8))
    place = torch.arange(8, device=positive.device)
    return (positive.view(len(signs), -1, 8) << place).sum(-1).byte()


def unpack(packet, bits):
    if (packet.dtype != torch.uint8 or packet.ndim != 2
            or packet.size(1) != (bits + 7) // 8 or bits < 1):
        raise ValueError("invalid packet")
    place = torch.arange(8, device=packet.device)
    digits = ((packet.long().unsqueeze(-1) >> place) & 1).flatten(1)
    if digits[:, bits:].any():
        raise ValueError("nonzero padding")
    return (2 * digits[:, :bits] - 1).float()


class Opening(nn.Module):
    """First-order bits plus a declared list of within-packet products."""
    def __init__(self, bits, latent, pairs=(), width=8, rank=None):
        super().__init__()
        pairs = tuple(tuple(p) for p in pairs)
        if (bits < 1 or len(set(pairs)) != len(pairs)
                or not set(pairs) <= set(combinations(range(bits), 2))):
            raise ValueError("expected distinct, increasing bit pairs")
        self.bits = bits
        self.latent = latent
        count = bits + len(pairs)
        if rank is not None and not 1 <= rank <= count:
            raise ValueError("invalid opening rank")
        self.features = count if rank is None else rank
        self.maps = nn.ModuleDict({role: nn.Identity() if rank is None
                                   else nn.Linear(count, rank, bias=False)
                                   for role in ("body", "support")})
        self.register_buffer("pairs", torch.tensor(pairs, dtype=torch.long).reshape(-1, 2))
        self.kernel = nn.Sequential(nn.Linear(1, width), nn.Tanh(),
                                    nn.Linear(width, (self.features + 1)**2 * latent))

    def expand(self, role, signs):
        # The leading 1 admits a constant and both main effects.
        products = signs[:, self.pairs].prod(-1)
        features = self.maps[role](torch.cat((signs, products), 1))
        return torch.cat((torch.ones_like(signs[:, :1]), features), 1)

    def forward(self, body, support, command):
        if (body.ndim != 2 or body.shape != support.shape
                or body.shape[1] != self.bits or command.shape != (len(body), 1)):
            raise ValueError("expected paired rows and one command per row")
        n = self.features + 1
        matrix = self.kernel(command).view(len(body), n, n, self.latent)
        return torch.einsum("ni,nijd,nj->nd", self.expand("body", body), matrix,
                            self.expand("support", support))


def spread(values):
    """Unit standard deviation hinge. A penalty, not a guarantee of rank."""
    return (1 - (values.var(dim=0, correction=0) + 1e-4).sqrt()).relu().mean()


class CapsuleJEPA(nn.Module):
    def __init__(self, bits=16, pairs=(), latent=16, samples=25, rank=None):
        super().__init__()
        self.samples = samples
        self.encoder = nn.Sequential(nn.Linear(samples, 64), nn.GELU(), nn.Linear(64, latent))
        self.teacher = deepcopy(self.encoder).requires_grad_(False)
        self.heads = nn.ModuleDict({role: nn.Linear(latent * 2, bits)
                                    for role in ("body", "support")})
        self.opening = Opening(bits, latent, pairs, rank=rank)

    @classmethod
    def quadratic(cls, bits=16, rank=16, **kwargs):
        """All within-packet products, compressed before the two roles meet."""
        return cls(bits=bits, pairs=tuple(combinations(range(bits), 2)), rank=rank, **kwargs)

    def _write(self, role, histories):
        if histories.ndim != 3 or histories.shape[1:] != (2, self.samples):
            raise ValueError("expected two ordered reference traces per object")
        if not torch.isfinite(histories).all():
            raise ValueError("nonfinite reference")
        context = self.encoder(histories)
        logits = self.heads[role](context.flatten(1))
        return hard_bits(logits), logits, context

    @torch.no_grad()
    def seal(self, role, histories):
        return pack(self._write(role, histories)[0])

    @torch.no_grad()
    def predict(self, body_bytes, support_bytes, command):
        n = self.opening.bits
        dtype = next(self.opening.parameters()).dtype
        return self.opening(unpack(body_bytes, n).to(dtype),
                            unpack(support_bytes, n).to(dtype), command)

    @torch.no_grad()
    def update_teacher(self, decay):
        """Call once after a successful optimizer step."""
        if not 0 <= decay <= 1:
            raise ValueError("invalid EMA decay")
        for target, online in zip(self.teacher.parameters(), self.encoder.parameters()):
            target.lerp_(online, 1 - decay)

    def losses(self, bodies, supports, edges, command, futures, cycles):
        """Unweighted terms. Use graph.cycle_basis on the same ordered edges.

        Supply a scalar command. Each node gets one immutable pair of histories.
        cycles has orthonormal columns, is independent of targets and is constant.
        The cycle term is unavailable on a forest. Never treat it as a pass.
        """
        m = len(edges)
        if (m == 0 or edges.shape != (m, 2) or edges.dtype != torch.long
                or command.numel() != 1 or futures.shape != (m, self.samples)
                or cycles.ndim != 2 or cycles.shape[0] != m):
            raise ValueError("expected one fixed-command training graph")
        i, j = edges.T
        if (i.min() < 0 or j.min() < 0 or i.max() >= len(bodies)
                or j.max() >= len(supports)):
            raise ValueError("invalid node index")
        body, u, x = self._write("body", bodies)
        support, v, y = self._write("support", supports)
        prediction = self.opening(body[i], support[j], command.reshape(1, 1).expand(m, 1))
        with torch.no_grad():
            target = self.teacher(futures)
        error = prediction - target
        projected = cycles.detach().to(error).T @ error
        return {"edge": error.square().mean(),
                "cycle": projected.square().mean() if projected.numel() else None,
                "spread": (spread(x.flatten(0, 1)) + spread(y.flatten(0, 1))
                           + spread(u) + spread(v)) / 4}
