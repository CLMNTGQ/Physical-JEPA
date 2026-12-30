"""Fixed-code, fixed-command algebra. NumPy only. Use small acquisition blocks."""
import numpy as np


def _components(edges):
    """Object names are local to each side. Each observed pair appears once."""
    pairs = [tuple(row) for row in edges]
    if not pairs or any(len(row) != 2 for row in pairs) or len(set(pairs)) != len(pairs):
        raise ValueError("use distinct pairs at a single command")
    parent = {}

    def root(a):
        parent.setdefault(a, a)
        while a != parent[a]:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i, j in pairs:
        parent[root((0, i))] = root((1, j))
    groups = {}
    for idx, (i, _) in enumerate(pairs):
        groups.setdefault(root((0, i)), []).append(idx)
    return pairs, len(parent), list(groups.values())


def counts(edges):
    pairs, nodes, groups = _components(edges)
    return dict(edges=len(pairs), bodies=len({e[0] for e in pairs}),
                supports=len({e[1] for e in pairs}), components=len(groups),
                cycles=len(pairs) - nodes + len(groups))


def cycle_basis(edges):
    """Columns span the orthogonal complement of all object main effects.

    Componentwise construction avoids a full SVD on disconnected stars.
    The returned basis is dense. Precompute only on small training graphs.
    """
    pairs, nodes, groups = _components(edges)
    basis = np.zeros((len(pairs), len(pairs) - nodes + len(groups)))
    offset = 0
    for rows in groups:
        vertices = dict.fromkeys((side, obj) for k in rows
                                 for side, obj in enumerate(pairs[k]))
        rank = len(vertices) - 1
        size = len(rows) - rank
        if not size:
            continue
        index = {v: i for i, v in enumerate(vertices)}
        a = np.zeros((len(rows), len(index)))
        for r, k in enumerate(rows):
            i, j = pairs[k]
            a[r, index[0, i]], a[r, index[1, j]] = 1., -1.
        u, _, _ = np.linalg.svd(a, full_matrices=True)
        basis[rows, offset:offset + size] = u[:, rank:]
        offset += size
    return basis


def design(body, support, edges):
    """Use expanded features WITHOUT the constant, with nonnegative node IDs."""
    b, s, ij = np.asarray(body, float), np.asarray(support, float), np.asarray(edges)
    if (b.ndim != 2 or s.ndim != 2 or ij.ndim != 2 or ij.shape[1] != 2
            or not np.issubdtype(ij.dtype, np.integer) or (ij < 0).any()):
        raise ValueError("expected feature matrices and integer edges")
    return np.einsum("ni,nj->nij", b[ij[:, 0]], s[ij[:, 1]]).reshape(len(ij), -1)


def certificate(basis, z, contrast, tol=1e-10):
    """Minimum-norm witness or an invisible coefficient direction.

    Use an orthonormal cycle basis aligned with the rows of z. All tests are
    numerical at the declared relative tolerance. Check singular values too.
    """
    q, z, d = (np.asarray(a, float) for a in (basis, z, contrast))
    if (q.ndim != 2 or z.ndim != 2 or q.shape[0] != z.shape[0]
            or d.shape != (z.shape[1],) or not 0 < tol < 1
            or not np.allclose(q.T @ q, np.eye(q.shape[1]), atol=tol, rtol=tol)):
        raise ValueError("inconsistent design or basis")
    matrix = q.T @ z
    left, sigma, right = np.linalg.svd(matrix, full_matrices=False)
    keep = sigma > tol * max(1., sigma.max(initial=0.))
    coords = right[keep] @ d
    remainder = d - right[keep].T @ coords
    report = {"rank": int(keep.sum()), "residual": float(np.linalg.norm(remainder)),
              "singular_values": sigma}
    if not np.any(d):
        return dict(report, status="vacuous")
    if report["residual"] > tol * np.linalg.norm(d):
        return dict(report, status="unsupported", invisible=remainder / report["residual"])
    weights = q @ (left[:, keep] @ (coords / sigma[keep]))
    return dict(report, status="supported", weights=weights,
                gain=float(np.linalg.norm(weights)))


def center(a):
    """Remove row and column effects, uniform complete scalar table."""
    a = np.asarray(a, float)
    if a.ndim != 2:
        raise ValueError("expected a scalar table")
    return a - a.mean(0) - a.mean(1, keepdims=True) + a.mean()


def split_error(target, codes_b, codes_s, phi_b, phi_s, prediction):
    """Partition independent uniform double-swap MSE into three orthogonal terms.

    Every repeated code must have identical features. The predictor's centered
    table must be bilinear in those features. This is a diagnostic on a complete
    grid, never an estimator for a sparse graph.
    """
    def projections(codes, features):
        _, ix = np.unique(codes, axis=0, return_inverse=True)
        groups = np.eye(ix.max() + 1)[ix.reshape(-1)]
        p = groups @ np.linalg.pinv(groups)
        f = np.asarray(features, float)
        if not np.allclose(p @ f, f):
            raise ValueError("features leak information beyond the packet")
        h = f - f.mean(0)
        return p, h @ np.linalg.pinv(h)

    pb, hb = projections(codes_b, phi_b)
    ps, hs = projections(codes_s, phi_s)
    truth, fit = center(target), center(prediction)
    if not np.allclose(hb @ fit @ hs, fit):
        raise ValueError("prediction outside selected feature span")
    retained = pb @ truth @ ps
    accessible = hb @ truth @ hs

    def risk(e):
        return float(4 * np.mean(e**2))
    return dict(writing=risk(truth - retained), opening=risk(retained - accessible),
                fitting=risk(accessible - fit), total=risk(truth - fit))


def anchor_weights(features, delta):
    """Minimum-norm zero-sum weights for a contrast on one side of a full grid."""
    x = np.asarray(features, float)
    delta = np.asarray(delta, float)
    if x.ndim != 2 or delta.shape != (x.shape[1],):
        raise ValueError("inconsistent features")
    h = x - x.mean(0)
    weights = np.linalg.pinv(h.T, rcond=1e-10) @ delta
    weights -= weights.mean()
    if not np.allclose(x.T @ weights, delta, atol=1e-9, rtol=1e-9):
        raise ValueError("unsupported direction")
    return weights
