"""Coordinate descent solver with compressed updates."""
import numpy as np

def global_quartic_increment(old, norm2, diagonal, b_i):
    p = norm2 - old * old + diagonal
    q = b_i - diagonal * old
    roots = np.roots([1.0, 0.0, p, q])
    real = roots.real[np.abs(roots.imag) <= 1e-08 * (1 + np.abs(roots.real))]
    if not len(real):
        raise RuntimeError('No real stationary point.')
    for _ in range(2):
        derivative = 3 * real * real + p
        mask = np.abs(derivative) > 1e-14
        real[mask] -= (real[mask] ** 3 + p * real[mask] + q) / derivative[mask]
    t = real.astype(np.longdouble)
    objective = t ** 4 + 2 * np.longdouble(p) * t * t + 4 * np.longdouble(q) * t
    return float(real[int(np.argmin(objective))] - old)

def stored_coordinate_update(matrix, rows, x, b, stored, i, delta, tau):
    """Apply increments after the caller has made the selected b[i] exact."""
    (start, end) = matrix.indptr[i:i + 2]
    (indices, values) = (matrix.indices[start:end], matrix.data[start:end])
    existing = stored[indices].copy()
    x[i] += delta
    b[indices[existing]] += delta * values[existing]
    admission = ~existing & (np.abs(x[i] * values) > tau)
    admitted = indices[admission]
    if len(admitted):
        # Reconstruct this entry only if it is later selected for a line search.
        b[admitted] = delta * values[admission]
        stored[admitted] = True
    stored[i] = True
    return len(admitted)

def single_coordinate_start(matrix, tau, index=None):
    matrix = matrix.tocsc()
    rows = matrix.tocsr()
    n = matrix.shape[0]
    if index is None:
        index = int(np.argmin(matrix.diagonal()))
    diagonal = float(matrix[index, index])
    if diagonal >= 0:
        raise ValueError('Nonnegative diagonal cannot start from zero.')
    x = np.zeros(n)
    b = np.zeros(n)
    stored = np.zeros(n, dtype=bool)
    delta = float(np.sqrt(-diagonal))
    stored[index] = True
    count = stored_coordinate_update(matrix, rows, x, b, stored, index, delta, tau)
    selected = np.zeros(n, dtype=bool)
    selected[index] = True
    return dict(x=x, b=b, stored=stored, selected=selected, index=index, amplitude=delta, newly_admitted=count)


def solve(matrix, tau=0., max_iterations=600000,
          energy_tolerance=1e-15, gradient_tolerance=1e-12, return_history=False):
    if tau < 0 or not np.isfinite(tau) or max_iterations < 1:
        raise ValueError('Require finite tau>=0 and max_iterations>=1')
    columns = matrix.tocsc(copy=True)
    columns.sum_duplicates()
    columns.eliminate_zeros()
    rows = columns.tocsr()
    initial = single_coordinate_start(columns, tau)
    c, b, stored = initial['x'], initial['b'], initial['stored']
    selected = initial['selected']
    initial_c = c.copy() if return_history else None
    initial_stored_count = int(stored.sum())
    history = [] if return_history else None
    diagonal = columns.diagonal()
    previous = 0.
    converged = False
    for iteration in range(1, max_iterations+1):
        norm2 = float(c@c)
        i = int(np.argmax(np.where(stored, np.abs(b+norm2*c), -np.inf)))
        if not selected[i]:
            b[i] = float((rows.getrow(i) @ c)[0])
        selected[i] = True
        delta = global_quartic_increment(c[i], norm2, diagonal[i], b[i])
        stored_coordinate_update(columns, rows, c, b, stored, i, delta, tau)
        norm2 = float(c@c)
        reported = float(c@b/norm2)
        gradient = float(np.max(np.abs(b[stored]+norm2*c[stored]), initial=0.))
        if return_history:
            history.append((iteration, i, delta, int(stored.sum())))
        if abs(reported-previous) < energy_tolerance and gradient <= gradient_tolerance:
            converged = True
            break
        previous = reported
    row_indices = np.repeat(np.arange(len(c)), np.diff(rows.indptr))
    cc = c.astype(np.longdouble)
    energy = np.sum(rows.data.astype(np.longdouble)*cc[row_indices]*cc[rows.indices],
                    dtype=np.longdouble)/np.sum(cc*cc, dtype=np.longdouble)
    return dict(energy=energy, coefficients=c, b=b, stored=stored,
                stored_count=int(stored.sum()), selected_count=int(selected.sum()),
                iterations=iteration, converged=converged,
                initial_c=initial_c, initial_stored_count=initial_stored_count,
                history=np.asarray(history) if return_history else None)
