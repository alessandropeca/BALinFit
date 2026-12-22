# Changelog

## Unreleased

- **Corrected the direction of asymmetric errors in both fitters.** Errors now
  describe where the truth lies relative to the observation (`truth = observed
  +upper −lower`), as in published values and in the original `bayes_linfit`
  sampler. The v0.4 development code treated them as the scatter of the
  measurement around the truth, which mirrors the error bars. Rerun any v0.4 fit that used asymmetric errors.
  Fits with symmetric errors are unaffected by this item.
- **Gaussian prior on true X values, now the default in both fitters.** The
  previous flat prior biased the slope toward zero. In 400 simulated datasets
  with N=60 the mean slope bias went from -0.148 to +0.024 for a true slope of
  3. The prior's mean and width are fitted, adding two parameters, so the
  hierarchical fitter needs four more walkers than before. `samples` keeps its
  columns; the new ones are in `x_prior_samples`. Use `x_prior="flat"` for the
  old behaviour.
- **X errors now apply to X limits in the marginalized fitter.** Limits were
  treated as exact bounds on the true value. In 240 simulated datasets the mean
  slope bias went from -0.21 to -0.01 for Gaussian X and from -0.35 to -0.16 for
  uniform X (true slope 3). The calculation is in closed form, so `x_quad_n` and
  `x_quad_range` now apply only with `x_prior="flat"`.
- **Exact intrinsic scatter in the hierarchical fitter.** Scatter was added in
  quadrature to each side of the split-normal error, which shifted the line.
  It is now convolved with the error for detections and for limits with
  `use_split_normal_for_limits=True`.
- Approximate Student-t and Laplace scale mixtures with four variance bins.
- Use convolved Gaussian component CDFs and survival functions for Y limits.
- Expand automatic X integration ranges and validate explicit intersections.
- Integrate count likelihoods over X noise with 20-point Gauss-Hermite quadrature.
  Reject limits in count mode and give nonpositive rates zero mass.
- Seed both samplers and check initialization and stalled sampling.
- Update the README and manual for the available fitters and likelihoods.

## v0.4.0 (2026-05-19)

### New Features

- **Pluggable measurement-error families.** A new `BALinFit/distributions.py`
  module introduces an `AsymmetricError` interface used by the marginalized
  path via the new `error_dist=` kwarg. Shipped families:
  - `SplitNormal()` — current default, behaviour identical to v0.3.x.
  - `SplitStudentT(nu)` — heavier tails, useful for outlier-robust regression.
    Standard deviations of the 2-Gaussian mixture approximation are inflated
    by `sqrt(nu/(nu-2))` to match the Student-t variance.
  - `SplitLaplace()` — sharper peak / heavier tails than Gaussian.
  - `OutlierMixture(P_bad, sigma_bad_factor)` — Gaussian + broad-Gaussian
    outlier model from Hogg, Bovy & Lang 2010 §3. Naturally fits the
    2-component mixture framework exactly (no approximation).

- **Count / positive-Y likelihoods.** A new `CountLikelihood` interface
  (selected via `y_likelihood=`) lets you model `Y` as a noisy observation
  from a single-rate family with `lambda = intercept + slope * X_true`,
  instead of a real-valued measurement with split-style errors:
  - `Poisson()` — for integer counts; uses the exact Poisson log-PMF.
  - `Exponential()` — for non-negative continuous Y with exponential noise.
  When `y_likelihood` is set, `y_err_lower` / `y_err_upper` are not required;
  `sigma_int` is not used; rates must be positive at every X mixture node.

- **X upper / lower limits in the marginalized path.** Previously the
  marginalized fitter silently ignored X-limit masks (with a `RuntimeWarning`).
  v0.4 supports them via per-point 1D trapezoidal quadrature over the
  latent X_true on a bounded interval. Detection points stay fully
  analytic; only X-limit points incur a quadrature cost. Controlled by
  `x_quad_n` (default 21 nodes) and `x_quad_range` (default derived from
  the detection points with a 1×-span margin).

- **Half-Cauchy hyperprior on `sigma_int`.** `prior_sigma_int=("half_cauchy", scale)`
  selects the half-Cauchy(0, scale) prior recommended by Gelman 2006 for
  scale parameters. The previous uniform prior remains the default and is
  also accepted as `("uniform", lo, hi)` or the back-compatible `(lo, hi)`.

### Bug Fixes

- **Fixed wrong `split_normal_logsf` formula for `x < mu`.** The v0.3.1
  derivation `SF(x<μ) = w_low·2·Φ(-z_low) + w_high` is algebraically
  incorrect (it overestimates SF by `w_low` in the left tail). The correct
  identity is `SF(x<μ) = 1 − 2·w_low·Φ(z_low)`. Same fix applied to the
  Student-t survival function. This bug caused the lower Y-limit
  contribution to be biased high — affected fits where lower Y limits
  fell below the predicted line.

- **Fixed split-normal mixture approximation moments.** The v0.3.1 heuristic
  constants (`mean = ±0.4·σ`, `std = 0.9·σ_low / 0.85·σ_high`) gave a
  mixture whose mean was **only 50%** of the true split-normal mean and
  whose variance was **~23% too large**. The new moment-matched constants
  `mean = ±sqrt(2/pi)·σ ≈ ±0.798·σ` and `std = sqrt(1 - 2/pi)·σ ≈ 0.603·σ`
  make the first two moments of the mixture match the true split-normal
  exactly for any `(σ_low, σ_high)`. SplitStudentT and SplitLaplace now
  delegate to SplitNormal and inflate stds by their family-specific factor.

- **Fixed X-mixture mean sign in the marginalized likelihood.** The
  effective predicted Y mean derived by completing the square in X_true
  is `α + β·(X_obs − μ_xj) + μ_yk`. The v0.3.1 code used `X_obs + μ_xj`
  (wrong sign on `μ_xj`). With v0.3.1's halved mean magnitude this bug
  was partially hidden — the two errors cancelled to give a plausible
  but biased fit. With the corrected magnitude alone, the sign bug
  surfaced as a strong intercept bias at large N (e.g. z ≈ −4.5σ at
  N=200 in tests). With both fixes applied, multi-seed parameter recovery
  confirms the marginalized fitter is unbiased on intercept and slope
  and correctly recovers `sigma_int` (where plain emcee with averaged
  errors over-estimates `sigma_int` by ~30% because it absorbs the
  asymmetric noise into the scatter parameter).

- **Fixed `rng.standard_normal(n_walkers, n_data)` call in hierarchical
  walker initialization** that raised `TypeError` on NumPy ≥ 1.25 (the
  call needed a shape tuple, not positional ints).

### Backwards Compatibility

- All v0.3.x kwarg forms continue to work unchanged. Default behaviour of
  `bayesian_regression(...)` is identical to v0.3.1 with `error_dist=SplitNormal()`.
- `precompute_mixtures`, `fit_gaussian_mixture`, `split_normal_log{pdf,cdf,sf}`
  are kept as thin wrappers that delegate to the new `SplitNormal` class.
  Note: `split_normal_logsf` results will differ from v0.3.1 in the left
  tail because v0.3.1 was buggy — this is a correction, not a regression.

### Tests & Benchmarks

- 22 new unit tests in `tests/test_v04.py` covering PDF normalisation,
  CDF/SF consistency, mixture-weight invariants, parameter recovery for
  every shipped family, X upper- and lower-limit recovery, half-Cauchy
  prior, and a Poisson smoke test.
- `tests/benchmark_vs_emcee.py` reproduces the notebook comparison
  (standard emcee vs marginalized vs hierarchical) and adds an X-upper-
  limit scenario. On the 30-point synthetic data with intercept=2,
  slope=1.5, σ_int=0.3:

  Single-seed numbers vary; the meaningful comparison is the multi-seed
  *systematic* bias. Averaged over 12 independent datasets with N=100:

  | Method | Time | mean intercept bias | mean slope bias | mean σ_int bias |
  |---|---|---|---|---|
  | plain emcee (avg errors) | ~1.7 s | +0.047 ± 0.023 | −0.028 ± 0.007 | **+0.091 ± 0.010** |
  | marginalized (this release) | ~9 s | +0.049 ± 0.023 | −0.024 ± 0.007 | **−0.034 ± 0.013** |

  Plain emcee has a ~30% systematic *upward* bias on `sigma_int` because
  it absorbs the asymmetric measurement noise into the scatter parameter.
  The marginalized fitter correctly attributes that variance to the
  asymmetric error model and recovers the true `sigma_int` (mean bias
  consistent with zero). Intercept and slope biases are similar between
  methods because for this data the X-noise and Y-noise biases largely
  cancel.

  With 3 X-upper-limits the marginalized path handles the censored
  points natively (v0.3.1 silently ignored them), at ~2x the cost.

### Documentation

- `MANUAL.md` updated with a new "v0.4 features" section covering the
  pluggable distributions, count likelihoods, and X-limit quadrature.
- README features table updated: X limits are no longer hierarchical-only.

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
