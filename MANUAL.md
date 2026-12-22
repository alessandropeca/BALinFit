# BALinFit - User Manual

A comprehensive guide to using BALinFit for Bayesian linear regression with asymmetric measurement uncertainties.

---

## Table of Contents

1. [Introduction](#1-introduction)
2. [Installation](#2-installation)
3. [Quick Start](#3-quick-start)
4. [Understanding the Model](#4-understanding-the-model)
5. [Input Data Format](#5-input-data-format)
6. [Function Parameters](#6-function-parameters)
7. [Output Dictionary](#7-output-dictionary)
7b. [Error Families, Count Likelihoods, and Limits](#7b-error-families-count-likelihoods-and-limits)
8. [Examples](#8-examples)
9. [Choosing Parameters](#9-choosing-parameters)
10. [Troubleshooting](#10-troubleshooting)
11. [Mathematical Details](#11-mathematical-details)
12. [References](#12-references)

---

## 1. Introduction

### What is BALinFit?

BALinFit is a Bayesian linear regression tool designed specifically for data where:

- **Measurement errors are asymmetric** (different upper and lower uncertainties)
- **Errors exist in both X and Y** directions
- **Some data points are limits** (upper limits or lower limits, not detections)
- **Intrinsic scatter** exists beyond measurement errors

### Two Implementations

BALinFit offers two approaches:

| Approach | Parameters | Speed | Scalability | Recommended |
|----------|------------|-------|-------------|-------------|
| **Marginalized** (default) | 3 (+2 for the X prior) | Fast | Excellent | Yes |
| Hierarchical | 3 + N (+2 for the X prior) | Slow | Poor | Special cases |

**The marginalized approach** is recommended for most use cases. It uses a Gaussian mixture approximation to analytically integrate out latent X variables, resulting in 3 line parameters, plus 2 describing the X distribution, regardless of dataset size.

**The hierarchical approach** samples latent X_true values for each data point using split-normal measurement errors. It is useful when posterior estimates of true X values are needed. Its limit likelihoods use Gaussian approximations by default, or split-normal CDF/SF values with `use_split_normal_for_limits=True`.

### Why Use This?

Standard tools assume symmetric Gaussian errors. BALinFit properly handles:

| Feature | Standard Tools | BALinFit |
|---------|---------------|----------|
| Asymmetric Y errors | No | Yes |
| Asymmetric X errors | No | Yes |
| Upper/lower limits in Y | Limited | Yes |
| Upper/lower limits in X | No | Yes (both paths since v0.5) |
| Intrinsic scatter | Some | Yes (fitted, optional half-Cauchy prior) |
| Pluggable error family (Normal / Student-t / Laplace / outlier mix) | No | Yes (since v0.5) |
| Count Y likelihood (Poisson, Exponential) | Sometimes | Yes (since v0.5) |
| Scalability to 1000+ points | Yes | Yes (marginalized) |

---

## 2. Installation

### Prerequisites

```bash
pip install numpy scipy emcee corner matplotlib
```

### Using BALinFit

```python
# Default (marginalized, recommended)
from BALinFit import bayesian_regression

# Or import both approaches
from BALinFit import bayesian_regression  # Marginalized
from BALinFit import bayesian_regression_hierarchical  # Hierarchical
```

---

## 3. Quick Start

### Minimal Example

```python
import numpy as np
from BALinFit import bayesian_regression

# Your data
x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
y = np.array([2.1, 4.2, 5.8, 8.1, 10.2])

# Asymmetric errors (lower, upper)
x_err_lower = np.array([0.1, 0.12, 0.1, 0.15, 0.1])
x_err_upper = np.array([0.15, 0.1, 0.12, 0.1, 0.18])
y_err_lower = np.array([0.2, 0.25, 0.2, 0.3, 0.2])
y_err_upper = np.array([0.3, 0.2, 0.28, 0.2, 0.35])

# Run the fit
results = bayesian_regression(
    x, y,
    x_err_lower, x_err_upper,
    y_err_lower, y_err_upper,
    n_steps=3000,
    burn_in=1000
)

# Print results
print(f"Slope: {results['slope_median']:.3f} "
      f"+{results['slope_err_upper']:.3f} "
      f"-{results['slope_err_lower']:.3f}")
print(f"Intercept: {results['intercept_median']:.3f} "
      f"+{results['intercept_err_upper']:.3f} "
      f"-{results['intercept_err_lower']:.3f}")
```

### With Upper Limits

```python
# Some Y values are upper limits
y_upper_limits = np.array([False, False, True, False, False])

results = bayesian_regression(
    x, y,
    x_err_lower, x_err_upper,
    y_err_lower, y_err_upper,
    y_upper_limits=y_upper_limits,
    n_steps=5000
)
```

---

## 4. Understanding the Model

### The Linear Model

We fit the relation:
```
Y_true = intercept + slope × X_true + intrinsic_scatter
```

Where:
- `X_true` and `Y_true` are the true (unobserved) values
- `X_obs` and `Y_obs` are the observed (measured) values with errors
- `intrinsic_scatter` (σ_int) represents real physical scatter beyond measurement errors

### How Asymmetric Errors Are Handled

The marginalized approach approximates asymmetric errors using a **Gaussian mixture**. Split-normal uses two components.

```
Error distribution ≈ Σₖ wₖ·N(μₖ, σₖ²)
```

This allows the latent X_true to be integrated out analytically:

```
P(Y_obs | X_obs, α, β, σ_int) = ∫ P(Y_obs | X_true) · P(X_true | X_obs) dX_true
```

The result is a weighted sum of Gaussian integrals with closed-form solutions.

### Parameters Being Fitted

| Approach | Parameters | Count |
|----------|------------|-------|
| Marginalized | intercept, slope, σ_int, μ_x, τ_x | 5 |
| Hierarchical | intercept, slope, σ_int, X_true[0..N-1], μ_x, τ_x | 5 + N |

μ_x and τ_x are the mean and width of the Gaussian prior on X_true. With
`x_prior="flat"` they are absent. The sampler needs at least twice as many
walkers as parameters.

---

## 5. Input Data Format

### Required Arrays

All arrays must have the same length (N data points):

| Array | Type | Description |
|-------|------|-------------|
| `x` | float | Observed X values |
| `y` | float | Observed Y values |
| `x_err_lower` | float ≥ 0 | Lower X uncertainty (1-sigma) |
| `x_err_upper` | float ≥ 0 | Upper X uncertainty (1-sigma) |
| `y_err_lower` | float ≥ 0 | Lower Y uncertainty (1-sigma) |
| `y_err_upper` | float ≥ 0 | Upper Y uncertainty (1-sigma) |

Error bars describe where the true value lies relative to the observed one, as in a
published `5.0 +0.9 −0.3`: a large upper error means the truth may be higher.
If your errors instead describe how measurements scatter around the truth, swap
the lower and upper arrays.

### Optional Limit Arrays

| Array | Type | Description |
|-------|------|-------------|
| `x_upper_limits` | bool | True if X is an upper limit |
| `x_lower_limits` | bool | True if X is a lower limit |
| `y_upper_limits` | bool | True if Y is an upper limit |
| `y_lower_limits` | bool | True if Y is a lower limit |

### Symmetric Errors

If you have symmetric errors, pass the same value for both:

```python
x_err = np.array([0.1, 0.1, 0.1, 0.1, 0.1])

results = bayesian_regression(
    x, y,
    x_err_lower=x_err,
    x_err_upper=x_err,
    y_err_lower=y_err,
    y_err_upper=y_err
)
```

---

## 6. Function Parameters

### Main Function Signature (Marginalized, v0.5)

```python
bayesian_regression(
    x, y,                           # Required: data
    x_err_lower, x_err_upper,       # Required: X errors
    y_err_lower=None, y_err_upper=None,  # Required unless y_likelihood is set
    x_upper_limits=None,            # X limit flags (now supported here)
    x_lower_limits=None,
    y_upper_limits=None,            # Y limit flags
    y_lower_limits=None,
    error_dist=None,                # AsymmetricError; default SplitNormal()
    y_likelihood=None,              # CountLikelihood; default None (Gaussian Y via error_dist)
    n_walkers=32,                   # MCMC settings
    n_steps=5000,
    burn_in=1000,
    thin=10,
    prior_intercept=(-100, 100),    # Uniform prior bounds for intercept
    prior_slope=(-100, 100),        # Uniform prior bounds for slope
    prior_sigma_int=(0, 10),        # Uniform (lo, hi), ("uniform", lo, hi),
                                    # or ("half_cauchy", scale)
    x_min=None, x_max=None,         # Plot range
    x_quad_n=21,                    # X-limit quadrature nodes (flat X prior only)
    x_quad_range=None,              # X-limit integration window (flat X prior only)
    show_progress=True,
    make_corner=True,              # Create a corner plot
    random_seed=None,
    x_prior="gaussian",             # Prior on X_true: "gaussian" or "flat"
)
```

### MCMC Settings

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `n_walkers` | int | 32 | Number of MCMC walkers |
| `n_steps` | int | 5000 | MCMC steps per walker |
| `burn_in` | int | 1000 | Steps to discard as burn-in |
| `thin` | int | 10 | Thinning factor |

### Prior Bounds

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `prior_intercept` | tuple | (-100, 100) | Uniform prior range for intercept |
| `prior_slope` | tuple | (-100, 100) | Uniform prior range for slope |
| `prior_sigma_int` | tuple | (0, 10) | Prior on σ_int (see below) |
| `x_prior` | str | "gaussian" | Prior on X_true (see below) |

`x_prior="gaussian"` fits the mean and width of the X distribution together with
the line. `x_prior="flat"` assumes every X value is equally likely, which biases
the slope toward zero when X errors are not small compared with the spread in X.
The Gaussian does not need to match the X distribution closely: simulations with
uniform and with skewed (exponential) X both recovered the slope.

Accepted forms for `prior_sigma_int`:

- `(lo, hi)` — uniform on `[lo, hi]` (back-compatible default).
- `("uniform", lo, hi)` — explicit uniform.
- `("half_cauchy", scale)` — half-Cauchy(0, scale), as recommended by
  Gelman 2006 for hierarchical scale parameters. The density is
  `p(σ) = 2 / (π·scale·(1 + (σ/scale)²))` for σ ≥ 0.

---

## 7. Output Dictionary

### Parameter Estimates

| Key | Type | Description |
|-----|------|-------------|
| `intercept_median` | float | Posterior median of intercept |
| `intercept_err_lower` | float | Lower uncertainty |
| `intercept_err_upper` | float | Upper uncertainty |
| `slope_median` | float | Posterior median of slope |
| `slope_err_lower` | float | Lower uncertainty on slope |
| `slope_err_upper` | float | Upper uncertainty on slope |
| `sigma_int_median` | float | Posterior median of intrinsic scatter |
| `sigma_int_err_lower` | float | Lower uncertainty on σ_int |
| `sigma_int_err_upper` | float | Upper uncertainty on σ_int |

### Prediction Band

| Key | Type | Description |
|-----|------|-------------|
| `x_plot` | ndarray (100,) | X values for plotting |
| `y_median` | ndarray (100,) | Median prediction |
| `y_lower` | ndarray (100,) | 16th percentile (lower 1σ) |
| `y_upper` | ndarray (100,) | 84th percentile (upper 1σ) |

### Diagnostics

| Key | Type | Description |
|-----|------|-------------|
| `corner_figure` | Figure | Corner plot of parameters |
| `samples` | ndarray | Samples of intercept, slope, σ_int (then X_true for hierarchical) |
| `x_prior` | str | X prior used |
| `x_prior_samples` | ndarray or None | Samples of μ_x and τ_x |
| `autocorr_time` | ndarray or None | Autocorrelation times |
| `acceptance_fraction` | float | Mean acceptance rate |
| `converged` | bool or None | Whether chain appears converged |

---

## 7b. Error Families, Count Likelihoods, and Limits

### Pluggable Measurement-Error Families

The marginalized fitter accepts an `error_dist` family. Split-normal
uses two Gaussian components per axis, Student-t and Laplace use eight,
and the outlier mixture uses two. Symmetric cases can contain zero-weight
components. The number of components is determined by the family.

```python
from BALinFit import (
    bayesian_regression,
    SplitNormal, SplitStudentT, SplitLaplace, OutlierMixture,
)

results = bayesian_regression(
    x, y, x_err_lower, x_err_upper, y_err_lower, y_err_upper,
    error_dist=SplitStudentT(nu=5),
)
```

| Family | Description |
|---|---|
| `SplitNormal()` | Default asymmetric normal error model |
| `SplitStudentT(nu)` | Student-t scale mixture, with `nu > 2` |
| `SplitLaplace()` | Laplace scale mixture |
| `OutlierMixture(P_bad, sigma_bad_factor)` | Symmetric Gaussian outlier mixture |

The Student-t and Laplace approximations divide the variance distribution
into four probability bins and use each bin's mean variance. A finite
Gaussian mixture cannot reproduce the exact far tails. The outlier mixture
averages the two input scales and is itself a Gaussian mixture.

### Count and Positive-Y Likelihoods (Experimental)

**These fits can be strongly biased when the X distribution is far from
Gaussian**, for example skewed, and X errors are large. Test them on simulated
data like yours before relying on them.

Use `y_likelihood` for integer counts or non-negative continuous Y values.
The rate is `intercept + slope * X_true`. Y error arrays are ignored.

```python
from BALinFit import bayesian_regression, Poisson, Exponential

results = bayesian_regression(
    x_obs, y_counts, x_err_lower, x_err_upper,
    y_likelihood=Poisson(),
    prior_intercept=(0, 20), prior_slope=(0, 20),
)
```

For continuous observations, pass `y_likelihood=Exponential()`.
The fitter integrates numerically over X measurement noise. Nonpositive
rates have zero probability. X and Y limits are rejected with
count likelihoods. Intrinsic scatter does not enter this likelihood, so
its posterior follows the specified prior.

### X and Y Limits in the Marginalized Path

Boolean masks identify upper and lower limits. Put the limit itself in `x` or
`y`. The errors at that point describe the measurement error it would have at the
limit, so a point can lie slightly beyond an X or Y limit. Use very small errors if
the limit is an exact bound on the true value.

```python
x_upper_limits = np.zeros(len(x), dtype=bool)
x_upper_limits[-1] = True

results = bayesian_regression(
    x, y, x_err_lower, x_err_upper, y_err_lower, y_err_upper,
    x_upper_limits=x_upper_limits,
)
```

An X limit says little about how far beyond the limit X lies, so the result
depends on the assumed X distribution. In 240 simulated datasets with 60 points,
about 10 of them X limits, the mean slope bias was consistent with zero for
Gaussian X and -0.16 (true slope 3) for uniform X.

With `x_prior="flat"`, X limits are instead exact bounds on X_true and their X
errors are ignored. The integral then runs over a bounded window with `x_quad_n`
nodes. The default window expands the detection range to cover the limits. An
explicit `x_quad_range` is intersected with each permitted interval, and an empty
intersection raises an error. This option gave strongly biased slopes in the same
simulations.

`x_min` and `x_max` control the plotting range.

Both samplers use `random_seed` for reproducibility. Initialization
requires finite-probability walkers and raises an error if it cannot
find them. A stalled sampler also raises an error.

---

## 8. Examples

### Example 1: Basic Fit

```python
import numpy as np
import matplotlib.pyplot as plt
from BALinFit import bayesian_regression

# Generate data
np.random.seed(42)
n = 20
x_true = np.linspace(0, 5, n)
y_true = 1.0 + 2.0 * x_true + np.random.normal(0, 0.3, n)

# Add asymmetric errors
x_err_lower = np.abs(np.random.normal(0.1, 0.02, n))
x_err_upper = np.abs(np.random.normal(0.25, 0.05, n))
y_err_lower = np.abs(np.random.normal(0.15, 0.03, n))
y_err_upper = np.abs(np.random.normal(0.35, 0.07, n))

# Add noise
x_obs = x_true + np.random.normal(0, 0.1, n)
y_obs = y_true + np.random.normal(0, 0.2, n)

# Fit
results = bayesian_regression(
    x_obs, y_obs,
    x_err_lower, x_err_upper,
    y_err_lower, y_err_upper,
    n_steps=3000,
    random_seed=42
)

print(f"Slope: {results['slope_median']:.3f}")
print(f"Intercept: {results['intercept_median']:.3f}")
print(f"Intrinsic scatter: {results['sigma_int_median']:.3f}")
```

### Example 2: With Upper Limits

```python
# Mark some points as upper limits
y_upper_limits = np.zeros(n, dtype=bool)
y_upper_limits[[3, 7, 12]] = True  # Points 3, 7, 12 are upper limits

results = bayesian_regression(
    x_obs, y_obs,
    x_err_lower, x_err_upper,
    y_err_lower, y_err_upper,
    y_upper_limits=y_upper_limits,
    n_steps=5000
)
```

### Example 3: Plotting Results

```python
fig, ax = plt.subplots(figsize=(10, 6))

# Data with asymmetric error bars
ax.errorbar(x_obs, y_obs,
            xerr=[x_err_lower, x_err_upper],
            yerr=[y_err_lower, y_err_upper],
            fmt='o', color='black', label='Data', capsize=3)

# Best fit and confidence band
ax.plot(results['x_plot'], results['y_median'], 'r-', lw=2, label='Best fit')
ax.fill_between(results['x_plot'], results['y_lower'], results['y_upper'],
                alpha=0.3, color='red', label='68% CI')

ax.set_xlabel('X')
ax.set_ylabel('Y')
ax.legend()
plt.show()
```

### Example 4: Using Hierarchical Approach

```python
from BALinFit import bayesian_regression_hierarchical

# Use hierarchical if you need latent X_true posteriors
results = bayesian_regression_hierarchical(
    x_obs, y_obs,
    x_err_lower, x_err_upper,
    y_err_lower, y_err_upper,
    n_walkers=100,
    n_steps=5000
)

# Access latent X_true posteriors
x_true_samples = results['samples'][:, 3:]  # Shape: (n_samples, n_data)
```

---

## 9. Choosing Parameters

### MCMC Settings Guide (Marginalized)

| Dataset Size | n_walkers | n_steps | burn_in |
|--------------|-----------|---------|---------|
| Any size | 32 | 3000-5000 | 1000 |

The number of marginalized parameters does not grow with the data, so settings don't depend on dataset size.

### When to Use Hierarchical

Use `bayesian_regression_hierarchical` only if:
- You need posterior distributions of true X values
- You want to sample latent X values directly with the split-normal model
- Your dataset is small (< 50 points)

---

## 10. Troubleshooting

### "MCMC may not be converged"

**Solution**: Increase `n_steps`:
```python
results = bayesian_regression(..., n_steps=10000, burn_in=3000)
```

### Low Acceptance Fraction (< 0.1)

**Check** the prior bounds, initialization, and chain diagnostics. Adjust bounds when supported by the problem.
```python
results = bayesian_regression(
    ...,
    prior_intercept=(-500, 500),
    prior_slope=(-500, 500)
)
```

### σ_int Near Zero

This is expected if intrinsic scatter is small compared to measurement errors. Check the corner plot to see the posterior distribution.

---

## 11. Mathematical Details

### Gaussian Mixture Approximation

The mixtures describe the noise `observed − true`. Error bars locate the truth
relative to the observation, which is the mirror image, so in this section
`σ_low` is the reported upper error and `σ_high` is the reported lower error.

For each axis the chosen `AsymmetricError` family supplies a Gaussian mixture
with K components per data point.

```
f(σ_low, σ_high) ≈ Σₖ wₖ·N(μₖ, σₖ²)
```

For `SplitNormal` the constants are derived by moment matching so that
the mixture's mean and variance match the true split-normal exactly for
any `(σ_low, σ_high)`:

```
w_low = σ_low / (σ_low + σ_high),   w_high = σ_high / (σ_low + σ_high)
μ_low = -sqrt(2/π) · σ_low,         μ_high = +sqrt(2/π) · σ_high
σ_low^mix = sqrt(1 - 2/π) · σ_low,  σ_high^mix = sqrt(1 - 2/π) · σ_high
```

For `SplitStudentT(nu)` and `SplitLaplace`, the baseline mixture is
scaled over four bins with probability edges 0, 0.4, 0.85, 0.99, and 1.
The component means and standard deviations are multiplied by the square
root of the bin's conditional mean variance. This gives eight components
and approximates the tails with a finite mixture. `OutlierMixture` is
itself a two-component Gaussian mixture.

### Marginalized Likelihood (Detection Points)

With a flat X_true prior (`x_prior="flat"`) integrated out analytically, each
detection point contributes

```
P(Y_obs | X_obs, α, β, σ_int) = Σᵢⱼ wᵢˣ wⱼʸ · N(Y_obs | μᵢⱼ, σᵢⱼ²)
```

where

- μᵢⱼ = α + β·(X_obs − μᵢˣ) + μⱼʸ
- σᵢⱼ² = β²·(σᵢˣ)² + (σⱼʸ)² + σ_int²

The minus sign on `μᵢˣ` comes from completing the square in X_true: the
mixture of `(X_obs − X_true)` integrated against a flat X_true prior
reduces to a marginal in `X_obs` shifted by `−μᵢˣ`.

With the default Gaussian prior `X_true ~ N(μ_x, τ_x²)`, each X component is
combined with the prior first. Writing `mᵢ = X_obs − μᵢˣ` and
`kᵢ = τ_x² / (τ_x² + (σᵢˣ)²)`:

- `X_obs − μᵢˣ` becomes `μ_x + kᵢ·(mᵢ − μ_x)`
- `(σᵢˣ)²` becomes `kᵢ·(σᵢˣ)²`
- `wᵢˣ` becomes `wᵢˣ · N(mᵢ | μ_x, τ_x² + (σᵢˣ)²)`

μ_x and τ_x have uniform priors ten times wider than the range of the data.

Y limits replace each Gaussian component PDF with its CDF (upper) or
survival function (lower), using the convolved component variance.

### Marginalized Likelihood (X-Limit Points, v0.5)

With the default Gaussian prior, an X upper limit `L` contributes
`P(X_obs < L, Y_obs)`. For each pair of components, observed X and Y are jointly
Gaussian with means `μ_x + μᵢˣ` and `α + β·μ_x + μⱼʸ`, variances
`τ_x² + (σᵢˣ)²` and `β²·τ_x² + (σⱼʸ)² + σ_int²`, and covariance `β·τ_x²`. The
contribution is the Y density times the conditional normal CDF of X, or a
bivariate normal CDF if Y is also a limit. Lower limits use the opposite tail.

With a flat prior, the contribution for an upper limit at `x_obs[i]` is

```
P_i = ∫_{x_lo}^{x_obs[i]}  Σⱼ wⱼʸ · N(Y_obs[i] | α + β·X_true + μⱼʸ,
                                       (σⱼʸ)² + σ_int²)  dX_true
```

approximated by trapezoidal quadrature on `x_quad_n` nodes. X lower
limits use the interval `[x_obs[i], x_hi]`. The total log-likelihood
is the sum of the detection and X-limit contributions.

### Count Likelihoods

When `y_likelihood` is set, the rate is `λ(X_true) = α + β·X_true`.
For each X Gaussian component, the likelihood is integrated numerically
over the positive rates only (Gauss-Legendre quadrature); the rest of the
component has zero probability. The intrinsic-scatter
parameter does not enter the count likelihood and remains governed by
its prior. Limits are unsupported in this mode.

### Total Y Uncertainty (Real-Valued Y)

Both fitters convolve the measurement error with the Gaussian intrinsic scatter.
For the marginalized fitter each Gaussian component gains `σ_int²` in variance.
For the hierarchical fitter, with noise `r = Y_obs − Y_model`, scales `σ₋` below
and `σ₊` above zero, and `s± = √(σ±² + σ_int²)`:

```
P(r) = Σ± 2·σ±/(σ₋ + σ₊) · N(r | 0, s±²) · Φ(± r·σ± / (σ_int·s±))
```

The simplified hierarchical limits instead use one Gaussian of width
`√(σ_y_meas² + σ_int²)`.

### Hyperprior on σ_int (v0.5)

`prior_sigma_int=("half_cauchy", scale)` switches from a uniform prior
to half-Cauchy(0, scale):

```
p(σ_int) = 2 / (π·scale · (1 + (σ_int/scale)²))     for σ_int ≥ 0
```

Recommended for hierarchical variance components per Gelman 2006.

---

## 12. References

1. **Kelly, B. C. (2007)** — "Some Aspects of Measurement Error in Linear Regression of Astronomical Data", ApJ, 665, 1489.
2. **Foreman-Mackey, D., et al. (2013)** — "emcee: The MCMC Hammer", PASP, 125, 306.
3. **Hogg, D. W., Bovy, J., & Lang, D. (2010)** — "Data analysis recipes: Fitting a model to data", arXiv:1008.4686. Source of the outlier mixture used by `OutlierMixture`.
4. **Gelman, A. (2006)** — "Prior distributions for variance parameters in hierarchical models", Bayesian Analysis 1(3), 515. Source of the half-Cauchy hyperprior on σ_int.
5. **Split Normal Distribution** — [Wikipedia](https://en.wikipedia.org/wiki/Split_normal_distribution).

---

## Quick Reference

```python
from BALinFit import bayesian_regression

results = bayesian_regression(
    x, y, x_err_lower, x_err_upper, y_err_lower, y_err_upper,
    y_upper_limits=None,
    n_steps=5000, burn_in=1000
)

# Access results
slope = results['slope_median']
intercept = results['intercept_median']
sigma_int = results['sigma_int_median']

# Plot
plt.plot(results['x_plot'], results['y_median'], 'r-')
plt.fill_between(results['x_plot'], results['y_lower'], results['y_upper'], alpha=0.3)
```
