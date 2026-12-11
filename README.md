# Type 1 and Type 2 Numerical Experiments

Matrix generation, CDM energy comparisons, and a single-threshold linear convergence check. Matrices are generated in memory; results are printed to the terminal without creating plots or output files.

## Requirements

Python 3.10 or later, NumPy, and SciPy. Tested with:

```bash
python -m pip install numpy==2.2.4 scipy==1.15.2
```

## Energy Comparison

Run from this folder:

```bash
python -B run.py --case type1
python -B run.py --case type2

# Specify compression thresholds.
python -B run.py --case type1 --taus 1e-5 1e-4 1e-3
```

Each experiment first computes the uncompressed result at `tau=0`, then independently solves each positive threshold on the same matrix. The default thresholds are seven logarithmically spaced points:

```text
1e-6, 3.16228e-6, 1e-5, 3.16228e-5, 1e-4, 3.16228e-4, 1e-3
```

Output includes energy, `abs(E(tau)-E(0))`, iteration count, stored-coordinate count, and stopping status. The energy difference is relative to the computed uncompressed result. It is marked `provisional` if either run has not met the stopping conditions.

## Linear Convergence Check

Supply one matrix type and one threshold:

```bash
python -B check_linear.py --case type1 --tau 1e-4
python -B check_linear.py --case type2 --tau 1e-3
```

`--tau` is required and accepts one nonnegative value, including zero. Only the requested threshold is run.

The check fits `log10(f(c)-f(c_V))` against iteration, where

```text
f(c) = 2*c.T*H*c + (c.T*c)**2
```

Here, `c_V` is the independently computed optimizer in the run's final stored space. The fitting window uses all iterations after the last stored-set expansion with `1e-7 < f(c)-f(c_V) < 1e-3`.

Output includes slope, R-squared, per-step contraction factor, and fitting interval. Fewer than three eligible points produces no fit. This checks convergence toward the final stored-space optimum, rather than decay of the full-space energy error to zero.

## Solver Settings

Both entry points default to dimension 3000 and at most 600000 iterations; use `--n` and `--max-iterations` to change them. Each solve uses single-coordinate initialization and stops when both conditions hold:

- Energy change is less than `1e-15`.
- The maximum of `|b_i + ||c||^2 c_i|` over stored coordinates is at most `1e-12`.

The stored-coordinate set is distinct from coefficient support and the set of previously selected coordinates.

## Files

- `cdm.py`: CDM solver with coordinate selection over the stored set.
- `type1.py`: Type 1 matrix generator with a nonuniform exponential tail.
- `type2.py`: Type 2 matrix generator with a weighted path Laplacian and 30% edge-weight variation.
- `run.py`: energy comparison with the uncompressed baseline.
- `check_linear.py`: linear convergence check for one threshold.
