# ADMM-TV reconstruction

Gaia2D now provides an optional nonnegative, total-variation regularized
least-squares solver based on Section 3.2 of [McCann et al. (2016), *Fast 3D
reconstruction method for differential phase contrast X-ray CT*](https://bigwww.epfl.ch/publications/mccann1602.pdf),
DOI: [10.1364/OE.24.014564](https://doi.org/10.1364/OE.24.014564).
Existing entry points still default to Richardson-Lucy (RL).

## What transfers to Gaia

The paper separates the forward measurement model from regularized optimization.
ADMM alternates a quadratic image update (solved with conjugate gradients),
a proximal regularizer update, and a multiplier update. This is applicable to
Gaia's linear intensity measurements without using the paper's differential
phase-contrast measurement operator.

The implementation solves

```text
minimize  0.5 * sum_i weights_i * (A x + background - F)_i**2
          + tv_weight * sum_pixels (abs(D_north x) + abs(D_east x))
subject to x >= 0, with zero image values at pixels with no weighted coverage.
```

TV uses anisotropic, unscaled forward differences in output pixels, with zero
derivative at the outer image edge and no periodic wraparound. The nonnegativity
constraint is an additional split variable, rather than clipping the unconstrained
linear-system solution. Its projection also enforces zero uncovered pixels; TV
still penalizes differences to those zero pixels within the image.

The normal operator is evaluated exactly as `A.T @ (weights * (A @ x))`.
The data backprojection is cached once and the CG solver uses a diagonal
preconditioner. No dense normal matrix is stored. The optional weights are fixed
inverse sample variances; they are not estimated automatically from signed data.

This implements the paper's optimization framework, **not its complete fast
projector**. Sections 3.1 and 3.3 use Kaiser-Bessel basis functions and a
convolution approximation to the normal operator. That approximation relies on
adequately sampled, nearly bandlimited projections and translation invariance.
Gaia2D's pixel-centre binning, finite AL/AC windows, registration, and differing
native sample geometry do not automatically satisfy these assumptions. Applying
an FFT convolution in place of the existing normal operator needs its own
operator-error validation. No paper-level FFT speedup is claimed here.

The existing projector remains geometric: this change does not add a PSF/LSF,
absolute astrometry, or photometric calibration. Its reconstructed pixel flux
retains the interpretation of the corresponding existing workflow.

## Usage

```python
from gaia2d import reconstruct_from_scans

image, info = reconstruct_from_scans(
    flux, scan_angles,                 # (scan, CCD, AL); angles in radians
    method='admm_tv',
    tv_weight=0.01,                    # illustrative, not a calibrated default
    rho=1.0,
    n_iter=800,
    background=known_background,      # omit for already-subtracted samples
    return_info=True,
)
print(info['converged'], info['primal_residual'][-1], info['dual_residual'][-1])
```

For an existing sparse matrix, `gaia2d.ADMM_TV(F, A, n_side, ...)` returns
the flat image just like `Richardson_Lucy`. It accepts optional scalar or flat
`weights`, a known additive `background`, and `cg_tol` / `cg_maxiter`.
`reconstruct_from_scans` also accepts scan-shaped weights/background arrays.

`ADMM_TV` also accepts a real `scipy.sparse.linalg.LinearOperator`, including
the factored empirical-LSF operator from `build_psf_A`. Supply
`weighted_normal_diag=diag(A.T @ W @ A)` explicitly in that case. This must be
the exact diagonal for the supplied operator and weights, including any image
support mask; it determines both the preconditioner and uncovered pixels.
For `FactoredALProjection`, accumulate squared rows of
`A.response[start:stop] @ A.projection` in small blocks (weight each squared
row if using nonuniform weights). The forward and adjoint calculations still
use the factors directly. Existing reconstruction entry points retain their
previous measurement models.

For normalized, registered epoch profiles, including mixed 1D/2D native windows:

```python
from gaia2d.recon.rl import reconstruct_epoch

result = reconstruct_epoch(profiles, method='admm_tv', tv_weight=0.001, n_iter=800)
```

This entry point subtracts the supplied Gaia background exactly once. Negative
net samples remain in the least-squares fit. `result` retains the existing image,
coverage, prediction and sample-audit fields and adds `method` and flat
`solver_*` diagnostic fields, which can be saved to NPZ without pickle.

For simulated scenes, use `gaia2d run CONFIG.py --method admm_tv --tv-weight 0.01`.

## Parameter selection and interpretation

- `tv_weight` controls the estimator. Zero gives nonnegative least squares;
  larger values favor flatter images and can erase or broaden faint companions.
  Tune over a logarithmic sweep using held-out scans and injection/recovery tests.
  A low sample residual alone does not establish faithful morphology.
- The loss is a **sum**, not a mean. Duplicating observations without changing
  `tv_weight` weakens regularization relative to the data term. Flux units,
  normalized epoch profiles, output pixel size and variance weights also change
  the appropriate numerical value. Neither example weight is a recommendation.
- `rho` controls convergence speed, not the converged objective. Tight CG
  tolerances may be needed when requesting tight ADMM tolerances.
- Both primal and dual residuals must meet their recorded absolute/relative
  thresholds, and the latest CG solve must succeed, for `converged=True`.
  A positive `cg_status` reports an inner iteration limit. Increase iterations,
  adjust `rho`, or tighten the inner solve when convergence is inadequate.
- Objective and sample RMS histories include the initial zero image, so their
  length is `n_iter + 1`; constraint histories have length `n_iter`. The output
  is the nonnegative split variable, including when the iteration cap is reached.
  ADMM objectives need not decrease monotonically. TV can deliberately increase
  sample RMS while improving a reconstruction.

TV is a plausible prior for extended, piecewise smooth scenes. Sparse stellar
fields are a different prior regime from medical anatomy: this implementation
does not establish superiority over RL for Gaia binaries. Weighted Gaussian least
squares is useful for signed background-subtracted samples with read noise;
counting data with known backgrounds may instead favor a Poisson objective.

## Tests

`tests/test_iterative_reconstruction.py` checks the discrete gradient adjoint and
boundary conditions, an analytic TV solution, weighted nonnegative least squares
against SciPy's `nnls`, coverage, nonconvergence reporting, and scan/native-epoch
integration.
