"""Selected Type 2: diagonal block coupled to a weighted path Laplacian.
Default n3000, head mass85%, target eigenvalue-1, +/-30% path edge variation.
Requires NumPy and SciPy.
"""
import numpy as np
from scipy import sparse, linalg

def generate_type2(n=3000, head_weight=0.85, decay_ratio=0.9, eigenvalue=-1.0, edge_variation=0.3):
    if n < 6 or not 0 < head_weight <= 0.9 or (not 0 < decay_ratio < 1) or (eigenvalue >= 0) or (not 0 < edge_variation < 1):
        raise ValueError('Invalid nonuniform Type-2 parameters.')
    n1 = n // 2
    m = n - n1
    lam = eigenvalue
    base = -lam * decay_ratio / (1 - decay_ratio) ** 2
    rng_edges = np.random.default_rng()
    edges = base * (1 + edge_variation * rng_edges.uniform(-1, 1, m - 1))
    off = -edges
    ld = np.r_[edges[0], edges[:-1] + edges[1:], edges[-1]]
    lower = sparse.diags([off, ld, off], [-1, 0, 1], format='csr')
    rng = np.random.default_rng()
    other_diagonal = 2.0 + np.arange(n1 - 1) / max(1, n1 - 2)
    leaf = 0.01 * rng.uniform(0.5, 1.5, n1 - 1)
    links = np.arange(n1 - 1) % m
    sd = ld - lam
    np.add.at(sd, links, -leaf ** 2 / (other_diagonal - lam))
    band = np.zeros((3, m))
    band[0, 1:] = off
    band[1] = sd
    band[2, :-1] = off
    rhs = np.zeros(m)
    rhs[0] = 1.0
    lower_response = linalg.solve_banded((1, 1), band, rhs, check_finite=False)
    upper_response = leaf * lower_response[links] / (other_diagonal - lam)
    z = np.r_[upper_response, lower_response]
    g = np.sqrt((1 - head_weight) / head_weight) / np.linalg.norm(z)
    head_diagonal = lam + g * g * lower_response[0]
    cc = sparse.coo_matrix((-np.r_[g, leaf], (np.arange(n1), np.r_[0, links])), shape=(n1, m)).tocsr()
    h = sparse.bmat([[sparse.diags(np.r_[head_diagonal, other_diagonal]), cc], [cc.T, lower]], format='csr')
    u = np.sqrt(head_weight) * np.r_[1.0, g * z]
    u /= np.linalg.norm(u)
    return h
