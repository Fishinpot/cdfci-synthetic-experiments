"""Selected Type 1: n=3000, head mass85%, nonuniform exponential tail.
Requires NumPy and SciPy; no saved matrix input.
"""
import numpy as np
from scipy import linalg, sparse

def target(n=3000, head_weight=0.85):
    rng = np.random.default_rng()
    rates = np.clip(rng.lognormal(np.log(0.1), 0.9, n - 2), 0.015, 0.45)
    rates *= min(1.0, 300.0 / float(rates.sum()))
    tail = np.exp(-np.r_[0.0, np.cumsum(rates)])
    tail *= np.sqrt(1 - head_weight) / np.linalg.norm(tail)
    return (np.r_[np.sqrt(head_weight), tail], rates)

def build(n=3000, head_weight=0.85, sigma=0.5, block_size=32):
    (u, rates) = target(n, head_weight)
    rng = np.random.default_rng()
    t = np.zeros((n, n))
    t[0, 0] = -1.0
    eigenvalues = np.empty(n)
    eigenvalues[0] = -1.0
    for start in range(1, n, block_size):
        stop = min(n, start + block_size)
        (q, _) = linalg.qr(rng.normal(size=(stop - start, stop - start)))
        eig = 1 + sigma * rng.uniform(-1, 1, stop - start)
        t[start:stop, start:stop] = q * eig @ q.T
        eigenvalues[start:stop] = eig
    w = -u.copy()
    w[0] += 1.0
    w /= np.linalg.norm(w)
    v = t @ w
    z = float(w @ v)
    h = t - 2 * np.outer(w, v) - 2 * np.outer(v, w) + 4 * z * np.outer(w, w)
    return (h, u, rates, eigenvalues)

def sparsify_protected(h, head_floor=1e-12, max_lower_nnz=None):
    n = len(h)
    budget = int(n ** 1.5) if max_lower_nnz is None else int(max_lower_nnz)
    (i, j) = np.tril_indices(n, -1)
    v = h[i, j]
    protected = (j == 0) & (abs(v) >= head_floor) | (i == j + 1) & (v != 0)
    chosen = np.flatnonzero(protected)
    if len(chosen) > budget:
        raise ValueError('Protected edges exceed total sparsity budget.')
    rest = np.flatnonzero(~protected & (v != 0))
    remaining = min(budget - len(chosen), len(rest))
    if remaining:
        rest = rest[np.argpartition(-abs(v[rest]), remaining - 1)[:remaining]]
        chosen = np.r_[chosen, rest]
    lower = sparse.coo_matrix((v[chosen], (i[chosen], j[chosen])), shape=(n, n)).tocsr()
    matrix = (lower + lower.T + sparse.diags(h.diagonal())).tocsr()
    matrix.eliminate_zeros()
    return matrix


def generate_type1(n=3000):
    """Return the selected symmetric sparse matrix; generated in memory."""
    if n < 6:
        raise ValueError("n must be at least6")
    h, _, _, _ = build(n=n)
    return sparsify_protected(h)
