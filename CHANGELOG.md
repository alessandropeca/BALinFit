# Changelog

## v0.5.0 (2026-12-22)

Results change from earlier versions. Rerun fits made with v0.3.x or with
development copies of the unreleased v0.4.

### New Features

- **Gaussian prior on true X values, the default in both fitters.** A flat prior
  biases the slope toward zero. In 400 simulated datasets with N=60 the mean
  slope bias was -0.148 with the flat prior and +0.024 with the Gaussian one
  (true slope 3). The prior's mean and width are fitted, adding two parameters,
  so the hierarchical fitter needs four more walkers than before. `samples`
  keeps its columns; the new ones are in `x_prior_samples`. Use
  `x_prior="flat"` for the old behaviour.
- **Pluggable measurement-error families** in the marginalized fitter via
  `error_dist=`: `SplitNormal()` (default), `SplitStudentT(nu)`,
  `SplitLaplace()` and `OutlierMixture(P_bad, sigma_bad_factor)` from Hogg, Bovy
  & Lang 2010 §3. Student-t and Laplace are approximated with four variance
  bins; the outlier mixture is exact.
- **Count and positive-Y likelihoods (experimental)** via `y_likelihood=`:
  `Poisson()` and `Exponential()`, with rate `intercept + slope * X_true`. They
  integrate numerically over X errors and positive rates. Y errors and `sigma_int`
  are not used, and limits are rejected. Fits can be strongly biased when X is
  far from Gaussian and X errors are large.
- **X limits in the marginalized fitter**, which previously ignored them. They
  include the X error of the limit point in closed form. With
  `x_prior="flat"` they are exact bounds integrated numerically, controlled by
  `x_quad_n` and `x_quad_range`.
- **Half-Cauchy prior on `sigma_int`** via
  `prior_sigma_int=("half_cauchy", scale)`. The uniform prior remains the default.

### Bug Fixes

- **Error direction.** In both fitters, errors now describe where the truth lies
  relative to the observation (`truth = observed +upper −lower`), as in published
  values and in the original `bayes_linfit` sampler. Symmetric errors are
  unaffected.
- **Hierarchical X limits.** True X was confined to five error bars around the
  limit, which biased the slope and scatter when errors were small. Limit points
  are now unbounded under the Gaussian X prior.
- **Hierarchical intrinsic scatter.** Scatter was added in quadrature to each side
  of the split-normal error, which shifted the line. It is now convolved with the
  error for detections and for limits with `use_split_normal_for_limits=True`.
- **Hierarchical convergence check.** It now covers all parameters, including the
  latent X values and the X distribution, so `converged` can be False where it was
  True before.
- **Split-normal survival function.** For `x < mu` it is `1 − 2·w_low·Φ(z_low)`.
  The v0.3.1 formula was too large by `w_low` in the left tail.
- **Split-normal mixture moments.** The mixture now matches the mean and variance
  of the split-normal. The v0.3.1 constants gave half the mean and a variance
  about 23% too large.
- **Y limits** use the CDF and survival function of the convolved mixture.
- **Sampling.** Both samplers are seeded by `random_seed`, check that walkers start
  with finite probability, and raise an error if the chain stalls. Hierarchical
  walker initialization no longer fails on recent NumPy versions.

### Compatibility

- The original `bayes_linfit` module and `bayesian_regression_mcmc` are removed.
  Use `bayesian_regression`.
- v0.3.x keyword arguments still work, but default results differ because of the
  X prior and the fixes above.
- `precompute_mixtures`, `fit_gaussian_mixture` and `split_normal_log{pdf,cdf,sf}`
  remain available.

### Documentation

- New manual, example notebook, test suite and MIT licence file.

## v0.3.1 (2026-01-29)

### Critical Bug Fixes

- **Fixed `split_normal_logsf` catastrophic cancellation** in both `bayes_linfit_marginalized.py` and `bayes_linfit_hierarchical.py`. The survival function was previously computed as `log(1 - exp(log_cdf))`, which lost all floating-point precision when the CDF was near 1.0 (far right tail). Now computed directly using `norm.sf()`, giving correct results (e.g., `-53.2` instead of `-inf` for 10-sigma deviations).

- **X limits silently ignored in marginalized approach.** The `log_likelihood_marginalized` function accepted `x_upper_limits` and `x_lower_limits` parameters but never used them. Now emits a `RuntimeWarning` directing users to `bayesian_regression_hierarchical()` for X limit support.

- **Added input validation to marginalized module.** Previously, `bayesian_regression()` performed no input checks (unlike the hierarchical version). Now validates: array length consistency, minimum 2 data points, non-negative errors, NaN detection, conflicting Y limits, and MCMC parameter sanity (`burn_in < n_steps`, `thin >= 1`, `n_walkers >= 2 * n_dim`).

- **Vectorized Python for-loop in `log_prior_hierarchical`.** Replaced a pure Python `for` loop over all data points (executed on every MCMC step for every walker) with vectorized NumPy operations. Significant performance improvement for datasets with many points.

### Bug Fixes

- **Fixed division-by-zero in `precompute_mixtures_vectorized`.** When called directly (outside `bayesian_regression`) with zero errors, the weight computation `x_err_low / (x_err_low + x_err_high)` produced `NaN`. Now clamps inputs to a minimum of `1e-10`.

- **Added minimum error clamping to hierarchical module.** Errors are now floored at `1e-6` (matching the marginalized module) to prevent `NaN`/`Inf` from `split_normal_logpdf` when errors are exactly zero.

- **Fixed hardcoded sigma floor of `0.1` in hierarchical limit handling.** The floor for limit sigma values (`np.maximum(x_err_high[x_ul], 0.1)`) was scale-independent and could be absurdly large or small depending on data. Changed to `1e-6`, consistent with the error floor applied elsewhere.

- **Added NaN guard in `log_probability` functions.** Both marginalized and hierarchical `log_probability` now return `-np.inf` when the likelihood is `NaN` or `Inf`, preventing `emcee` from receiving invalid values.

- **Fixed walker initialization exceeding prior bounds.** In the hierarchical module, `initialize_walkers` now clips initial parameter values to fall within the specified prior bounds, preventing all walkers from starting at `-inf` log-probability when residual scatter exceeds the prior range.

- **Fixed `validate_inputs` called before `n_walkers` resolved.** The hierarchical module previously validated with a placeholder `n_walkers=50` when `n_walkers=None`, then computed the actual value afterward. Now resolves `n_walkers` first.

### Documentation Fixes

- **Fixed broken links in `README.md`.** Links pointed to `MANUAL_HIERARCHICAL.md` and `OPTION2B_HIERARCHICAL_MODEL.md`, neither of which existed. Corrected to `MANUAL.md`.

- **Fixed incorrect default values in `README.md`.** The Key Parameters table listed `burn_in=2000` and `n_walkers=auto`, but the default `bayesian_regression` (marginalized) uses `burn_in=1000` and `n_walkers=32`. Corrected.

- **Removed `use_split_normal_for_limits` from README parameter table.** This parameter only exists on the hierarchical function, not the default export.

- **Added missing parameters to README.** `thin`, `show_progress`, and `random_seed` were undocumented in the Key Parameters table.

- **Clarified X limits are hierarchical-only** in both `README.md` and `MANUAL.md` feature tables.

- **Removed `tqdm` from dependency list.** `tqdm` is not directly imported by either module (progress bars come from `emcee`).

### Code Quality

- **Removed unused `n_components` parameter** from `fit_gaussian_mixture`. The parameter was accepted but never used; the function always returned 1 or 2 components based on symmetry.

- **Replaced `np.random.seed()` with `np.random.default_rng()`** in both modules. The old approach mutated global NumPy random state, making functions non-thread-safe and affecting other code in the same process.

- **Vectorized walker initialization loop** in `initialize_walkers` (hierarchical module). Replaced per-walker and per-data-point Python loops with array operations.

### `setup.py`

- Fixed placeholder URL (`yourusername` -> `alessandropeca`).
- Added `python_requires='>=3.8'`.
- Added minimum version pin `emcee>=3.0`.
- Removed `tqdm` from `install_requires`.
