"""Check linear convergence for ONE matrix type and ONE supplied threshold.

Usage: python -B check_linear.py --case type1 --tau 1e-4
Requires NumPy and SciPy. No uncompressed baseline, threshold scan or files.
"""
import os
for _key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[_key] = '1'
import argparse
import numpy as np
from scipy.sparse.linalg import eigsh
from cdm import solve
from type1 import generate_type1
from type2 import generate_type2


def linear_diagnostic(matrix, result):
    """Fit log10(f(c)-f(c_V)) after final stored-set expansion.

    c_V is the independent optimum in THIS run's final stored space. This is
    distinct from convergence of the full-space energy error to zero.
    """
    h = matrix.tocsr()
    indices = np.flatnonzero(result['stored'])
    sub = h[indices][:, indices].tocsr()
    if len(indices) <= 3:
        _, vectors = np.linalg.eigh(sub.toarray())
        local = vectors[:, 0]
    else:
        _, vectors = eigsh(sub, k=1, which='SA', tol=1e-13,
                           v0=result['coefficients'][indices], maxiter=100000)
        local = vectors[:, 0]
    unit = np.zeros(h.shape[0])
    unit[indices] = local/np.linalg.norm(local)
    lam = float(unit@(h@unit))
    if lam >= 0:
        print('  Linear check unavailable: nonnegative restricted eigenvalue.')
        return None
    residual = np.linalg.norm((h@unit-lam*unit)[indices])
    if residual > 1e-9*max(1., abs(lam)):
        raise RuntimeError('Restricted reference eigenpair is insufficiently accurate')
    c = result['initial_c'].copy()
    steps = result['history']
    gaps = []
    for step in steps:
        c[int(step[1])] += step[2]
        e = c-float(unit@c)*unit
        # Stable identity; avoid subtracting nearly equal objective values.
        gaps.append(float(2*e@(h@e-lam*e)+(c@c+lam)**2))
    np.testing.assert_allclose(c, result['coefficients'], atol=1e-13, rtol=0)
    gaps = np.asarray(gaps)
    iterations = steps[:, 0]
    changes = np.flatnonzero(steps[:, 3] > np.r_[result['initial_stored_count'], steps[:-1, 3]])
    last_expansion = int(iterations[changes[-1]]) if len(changes) else 0
    mask = (iterations > last_expansion) & (gaps > 1e-7) & (gaps < 1e-3)
    if mask.sum() < 3:
        print('  Linear check: insufficient points after expansion within the fixed error band.')
        return None
    x, y = iterations[mask], np.log10(gaps[mask])
    slope, intercept = np.polyfit(x, y, 1)
    residuals = y-(slope*x+intercept)
    r2 = 1-float(residuals@residuals/np.sum((y-y.mean())**2))
    ratio = float(10**slope)
    status = 'final stored space' if result['converged'] else 'provisional stored space'
    print(f'  Linear check: log10 slope={slope:.8f}, R2={r2:.8f}, '
          f'per-step ratio={ratio:.8f}, window={int(x[0])}..{int(x[-1])}, '
          f'points={mask.sum()}, {status}', flush=True)
    return dict(slope=float(slope), R2=r2, ratio=ratio,
                first=int(x[0]), last=int(x[-1]), points=int(mask.sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=['type1', 'type2'], default='type1')
    parser.add_argument('--tau', type=float, required=True, help='One finite nonnegative threshold')
    parser.add_argument('--n', type=int, default=3000)
    parser.add_argument('--max-iterations', type=int, default=600000)
    args = parser.parse_args()
    if args.n < 6 or args.max_iterations < 1:
        parser.error('Require n>=6 and max-iterations>=1')
    if args.tau < 0 or not np.isfinite(args.tau):
        parser.error('tau must be finite and nonnegative')
    matrix = (generate_type1 if args.case == 'type1' else generate_type2)(args.n)
    result = solve(matrix, args.tau, max_iterations=args.max_iterations, return_history=True)
    print(f"{args.case}, n={args.n}, tau={args.tau:g}: E={result['energy']:.16f}, "
          f"steps={result['iterations']}, stored={result['stored_count']}, "
          f"converged={result['converged']}", flush=True)
    linear_diagnostic(matrix, result)


if __name__ == '__main__':
    main()
