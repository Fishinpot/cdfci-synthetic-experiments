"""Run from this folder; requires only NumPy and SciPy.

Examples:
    python -B run.py --case type1
    python -B run.py --case type2 --taus 1e-5 1e-4 1e-3

Default n=3000. Each matrix is generated in memory. First solve tau=0, then
solve each positive tau independently and print |E(tau)-E(0)| in original
energy units. No plotting, scaling, matrix files or output files.
The Type2 baseline may take several minutes. A capped, unconverged run is
explicitly flagged; its difference is provisional rather than a final error.
"""
import os
for _key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[_key] = '1'
import argparse
import numpy as np
from cdm import solve
from type1 import generate_type1
from type2 import generate_type2




def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=['type1', 'type2', 'both'], default='both')
    parser.add_argument('--n', type=int, default=3000)
    parser.add_argument('--taus', type=float, nargs='+', default=None)
    parser.add_argument('--max-iterations', type=int, default=600000)
    args = parser.parse_args()
    if args.taus is None:
        args.taus = [
            1e-6, 3.162277660168379e-6, 1e-5, 3.1622776601683795e-5,
            1e-4, 3.1622776601683794e-4, 1e-3]
    if args.n < 6 or args.max_iterations < 1:
        parser.error('Require n>=6 and max-iterations>=1')
    if any(t <= 0 or not np.isfinite(t) for t in args.taus):
        parser.error('Specify positive finite taus; tau=0 is always run first')
    cases = ['type1', 'type2'] if args.case == 'both' else [args.case]
    for case in cases:
        matrix = (generate_type1 if case == 'type1' else generate_type2)(args.n)
        print(f'\n{case}, n={args.n}', flush=True)
        baseline = solve(matrix, 0., max_iterations=args.max_iterations)
        print(f"tau=0: E={baseline['energy']:.16f}, steps={baseline['iterations']}, "
              f"stored={baseline['stored_count']}, converged={baseline['converged']}", flush=True)
        for tau in args.taus:
            result = solve(matrix, tau, max_iterations=args.max_iterations)
            error = abs(result['energy']-baseline['energy'])
            status = 'final' if baseline['converged'] and result['converged'] else 'provisional'
            print(f"tau={tau:.8g}: E={result['energy']:.16f}, "
                  f"|E-E(tau=0)|={error:.8e}, steps={result['iterations']}, "
                  f"stored={result['stored_count']}, converged={result['converged']}, {status}",
                  flush=True)


if __name__ == '__main__':
    main()
