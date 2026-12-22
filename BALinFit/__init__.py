"""
BALinFit: Bayesian Linear Regression with Asymmetric Errors

Two implementations are available:

- Marginalized (default): integrates latent X_true analytically via a
  Gaussian mixture approximation of the chosen error family.
  Five parameters: intercept, slope, sigma_int, and the mean and width of the
  X distribution. Fast and scalable. Supports X and Y limits, pluggable error
  families, and (experimental) count likelihoods.

- Hierarchical: samples latent X_true for each data point. More parameters
  (5 + N), slower; uses the split-normal distribution and supports X limits.

With ``x_prior="flat"`` both fitters have two parameters fewer.
"""

from .bayes_linfit_marginalized import (
    bayesian_regression,
    fit_gaussian_mixture,
    precompute_mixtures,
    split_normal_logpdf,
    split_normal_logcdf,
    split_normal_logsf,
)

from .bayes_linfit_hierarchical import (
    bayesian_regression as bayesian_regression_hierarchical,
)

from .distributions import (
    AsymmetricError,
    SplitNormal,
    SplitStudentT,
    SplitLaplace,
    OutlierMixture,
    CountLikelihood,
    Poisson,
    Exponential,
)

__version__ = "0.5.0"
__author__ = "Alessandro Peca"

__all__ = [
    "bayesian_regression",
    "bayesian_regression_hierarchical",
    "fit_gaussian_mixture",
    "precompute_mixtures",
    "split_normal_logpdf",
    "split_normal_logcdf",
    "split_normal_logsf",
    "AsymmetricError",
    "SplitNormal",
    "SplitStudentT",
    "SplitLaplace",
    "OutlierMixture",
    "CountLikelihood",
    "Poisson",
    "Exponential",
]
