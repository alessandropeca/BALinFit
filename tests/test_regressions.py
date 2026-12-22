"""Regression tests for sampler initialization and error mixtures."""

import importlib

import numpy as np
import pytest
from scipy.stats import norm

from BALinFit import (
    SplitLaplace,
    SplitStudentT,
    bayesian_regression,
    bayesian_regression_hierarchical,
)
from BALinFit.bayes_linfit_hierarchical import _prepare_walkers


FITTERS = [bayesian_regression, bayesian_regression_hierarchical]


def fit_args():
    x = np.array([-1.0, 0.0, 1.0, 2.0])
    y = 10.0 - 3.0 * x + np.array([0.01, -0.02, 0.02, -0.01])
    err = np.full(len(x), 0.1)
    return (x, y, err, err, err, err), dict(
        n_walkers=18, n_steps=32, burn_in=8, thin=2,
        prior_intercept=(9.999, 10.001),
        prior_slope=(-3.0002, -2.9998),
        prior_sigma_int=(0.019, 0.021),
        show_progress=False, make_corner=False, random_seed=2**40 + 7,
    )


@pytest.mark.parametrize("fit", FITTERS)
def test_narrow_priors_and_reproducible_seed(fit):
    args, kwargs = fit_args()
    state = np.random.get_state()
    try:
        np.random.seed(17)
        first = fit(*args, **kwargs)
        np.random.seed(43)
        second = fit(*args, **kwargs)
    finally:
        np.random.set_state(state)
    np.testing.assert_array_equal(first["samples"], second["samples"])
    samples = first["samples"]
    for col, key in enumerate(("prior_intercept", "prior_slope", "prior_sigma_int")):
        lo, hi = kwargs[key]
        assert np.all((lo < samples[:, col]) & (samples[:, col] < hi))
    assert first["acceptance_fraction"] > 0
    assert first["corner_figure"] is None


def test_half_cauchy_initialization():
    args, kwargs = fit_args()
    kwargs.update(prior_sigma_int=("half_cauchy", 0.25))
    result = bayesian_regression(*args, **kwargs)
    assert np.all(np.isfinite(result["samples"]))
    assert np.all(result["samples"][:, 2] > 0)


@pytest.mark.parametrize("fit", FITTERS)
def test_invalid_mcmc_settings(fit):
    args, kwargs = fit_args()
    for change, message in (({"thin": 0}, "thin"), ({"thin": 25}, "thin"),
                            ({"burn_in": -1}, "burn_in"),
                            ({"n_walkers": 2}, "n_walkers")):
        with pytest.raises(ValueError, match=message):
            fit(*args, **dict(kwargs, **change))


def test_nonfinite_positions_are_replaced():
    class Sampler:
        def compute_log_prob(self, pos):
            return np.where(pos[:, 0] > 0, 0.0, -np.inf), None

    pos = np.array([[1.0], [-1.0]])
    result = _prepare_walkers(Sampler(), pos, lambda n: np.ones((n, 1)))
    np.testing.assert_array_equal(result, [[1.0], [1.0]])


@pytest.mark.parametrize("fit", FITTERS)
def test_impossible_initialization_fails(fit, monkeypatch):
    module = importlib.import_module(fit.__module__)
    name = "log_probability_hierarchical" if "hierarchical" in fit.__module__ else "log_probability"
    monkeypatch.setattr(module, name, lambda *args: -np.inf)
    args, kwargs = fit_args()
    with pytest.raises(ValueError, match="finite log probability"):
        fit(*args, **kwargs)


@pytest.mark.parametrize("fit", FITTERS)
def test_zero_acceptance_fails(fit, monkeypatch):
    class StalledSampler:
        def __init__(self, n_walkers, *args, **kwargs):
            self.acceptance_fraction = np.zeros(n_walkers)

        def compute_log_prob(self, pos):
            return np.zeros(len(pos)), None

        def run_mcmc(self, *args, **kwargs):
            pass

    module = importlib.import_module(fit.__module__)
    monkeypatch.setattr(module.emcee, "EnsembleSampler", StalledSampler)
    args, kwargs = fit_args()
    with pytest.raises(RuntimeError, match="acceptance"):
        fit(*args, **kwargs)


@pytest.mark.parametrize("family,variance", [
    (SplitStudentT(nu=5), 5 / 3), (SplitLaplace(), 2.0),
])
def test_heavy_tailed_mixture(family, variance):
    weights, means, stds = family.mixture_approx(np.array([1.0]), np.array([1.0]))
    w, m, s = weights[0], means[0], stds[0]
    assert np.sum(w) == pytest.approx(1)
    mean = np.sum(w * m)
    assert mean == pytest.approx(0, abs=1e-12)
    assert np.sum(w * (s**2 + m**2)) - mean**2 == pytest.approx(variance)
    x = 6 * np.sqrt(variance)
    density = np.sum(w * norm.pdf(x, loc=m, scale=s))
    assert density > norm.pdf(x, scale=np.sqrt(variance))


@pytest.mark.parametrize("family", [SplitStudentT(nu=5), SplitLaplace()])
def test_asymmetric_mixture_weights_and_shape(family):
    weights, means, stds = family.mixture_approx(np.array([0.5]), np.array([2.0]))
    w, m, s = weights[0], means[0], stds[0]
    assert np.sum(w[m < 0]) == pytest.approx(0.2)
    assert np.sum(w[m > 0]) == pytest.approx(0.8)
    assert np.sum(w * m) > 0
    assert np.sum(w * norm.pdf(3, loc=m, scale=s)) > np.sum(w * norm.pdf(-3, loc=m, scale=s))


@pytest.mark.parametrize("change", [
    {"x": 1.0},
    {"y": [[1.0, 2.0, 3.0, 4.0]]},
    {"x_err_lower": [0.1, 0.1, np.nan, 0.1]},
    {"y_err_upper": [0.1, 0.1, np.inf, 0.1]},
    {"x_upper_limits": [[False, False, False, False]]},
])
def test_hierarchical_invalid_inputs(change):
    args, kwargs = fit_args()
    inputs = dict(zip(("x", "y", "x_err_lower", "x_err_upper",
                       "y_err_lower", "y_err_upper"), args))
    inputs.update(change)
    with pytest.raises(ValueError):
        bayesian_regression_hierarchical(**inputs, **kwargs)


def test_hierarchical_scatter_must_be_positive():
    from BALinFit.bayes_linfit_hierarchical import log_prior_hierarchical

    x = np.array([0.0, 1.0])
    err = np.ones(2)
    theta = np.array([0.0, 0.0, -0.5, 0.0, 1.0])
    assert log_prior_hierarchical(theta, 2, x, err, err, prior_sigma_int=(-1, 1)) == -np.inf
