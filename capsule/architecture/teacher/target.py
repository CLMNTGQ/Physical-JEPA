"""A common metric for signed changes across commands. No held outcomes."""
import torch


def projector(edges):
    """Orthogonal projection onto changes of support within each body."""
    if edges.ndim != 2 or edges.shape[1] != 2 or len(edges) < 1:
        raise ValueError("two columns of edge indices required")
    same = (edges[:, None, 0] == edges[None, :, 0]).double()
    return torch.eye(len(edges), device=edges.device, dtype=torch.double)-same/same.sum(1, True)


@torch.no_grad()
def repair(y, z, p, *, identity=False):
    """Closest target preserving all signed-contrast inner products.

    y,z are equally wide [commands, observed pairs, coordinates] tensors.
    p is the same square orthogonal contrast projector at each command.
    It has to be formed from the observed pairs only. Detach both targets.
    """
    if (y.ndim != 3 or y.shape != z.shape or p.shape != (y.shape[1],)*2
            or not torch.isfinite(y).all() or not torch.isfinite(z).all()
            or not torch.isfinite(p).all()):
        raise ValueError("use finite aligned targets and an orthogonal projector")
    x, h = p @ y, p @ z
    if identity:
        q = torch.eye(y.shape[-1], dtype=y.dtype, device=y.device)
    else:
        u, _, vh = torch.linalg.svd(x.flatten(0, 1).T @ h.flatten(0, 1))
        q = u @ vh
    return z-h+x @ q, q


@torch.no_grad()
def diagnostics(y, z, p):
    """Cost of a common orientation relative to fitting each command alone."""
    x, h = p @ y, p @ z
    cov = x.transpose(-1, -2) @ h
    per = torch.linalg.svdvals(cov).sum()
    common = torch.linalg.svdvals(cov.sum(0)).sum()
    denom = x.square().sum()
    if not denom > 0:
        raise ValueError("no response variation")
    return dict(shared_cost=float((denom+h.square().sum()-2*common)/denom),
                excess=float((2*(per-common))/denom))


def effective_rank(z):
    w = z.flatten(0, 1)
    w = w-w.mean(0)
    s = torch.linalg.svdvals(w).square()
    return float(s.sum().square()/s.square().sum()) if s.sum() > 0 else 0.


def fit_readout(y, z, p):
    """One linear probe for every command, fitted on observed differences."""
    x, v = (p @ z).flatten(0, 1), (p @ y).flatten(0, 1)
    return torch.linalg.pinv(x, rtol=1e-8) @ v
