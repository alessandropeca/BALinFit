"""Gaussian X prior and exact scatter convolution, checked against direct integration."""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import minimize
from scipy.stats import norm, poisson

from BALinFit import (
    Poisson, bayesian_regression, bayesian_regression_hierarchical, precompute_mixtures,
)
from BALinFit.bayes_linfit_hierarchical import (
    _convolved_logcdf, _convolved_logpdf, _convolved_logsf,
    log_probability_hierarchical, split_normal_logpdf,
)
from BALinFit.bayes_linfit_marginalized import (
    _build_xlimit_data, _count_log_like, _detection_log_like,
    _prepare_count_quadrature, _xlimit_log_like,
)
from BALinFit.distributions import SplitNormal

FITTERS = [bayesian_regression, bayesian_regression_hierarchical]
HYPER = (1.0, 0.8)
A, B, SCATTER = 0.4, -1.3, 0.3


def mixture_pdf(mix, axis, noise):
    return sum(w * norm.pdf(noise, m, s) for w, m, s in
               zip(*(mix[f"{axis}_{k}"][0] for k in ("weights", "means", "stds"))))


@pytest.mark.parametrize("censor", [None, "upper", "lower"])
def test_detection_matches_integral_over_latent_x(censor):
    x, y = 1.7, -0.9
    mix = precompute_mixtures([0.5], [0.2], [0.3], [0.6])
    y_mix = list(zip(*(mix[f"y_{k}"][0] for k in ("weights", "means", "stds"))))

    def y_term(line):
        fn = {None: norm.pdf, "upper": norm.cdf, "lower": norm.sf}[censor]
        return sum(w * fn(y, line + m, np.hypot(s, SCATTER)) for w, m, s in y_mix)

    expected = quad(lambda t: norm.pdf(t, *HYPER) * mixture_pdf(mix, "x", x - t)
                    * y_term(A + B * t), -6, 8, points=[x], epsabs=1e-13, limit=200)[0]
    masks = [np.array([censor == c]) for c in ("upper", "lower")]
    actual = _detection_log_like(A, B, SCATTER, np.array([x]), np.array([y]), mix, *masks,
                                 x_hyper=HYPER)
    assert actual == pytest.approx(np.log(expected), abs=1e-7)


def test_count_likelihood_matches_integral_over_latent_x():
    x, y = 1.7, 9.0
    mix = precompute_mixtures([0.5], [0.2], [0.1], [0.1])
    expected = quad(lambda t: norm.pdf(t, *HYPER) * mixture_pdf(mix, "x", x - t)
                    * poisson.pmf(y, 10 + 2 * t), -4, 8, points=[x], epsabs=1e-13, limit=200)[0]
    quadrature = _prepare_count_quadrature(np.array([x]), mix, HYPER)
    actual = _count_log_like(10.0, 2.0, np.array([y]), Poisson(), quadrature)
    assert actual == pytest.approx(np.log(expected), abs=1e-7)


def test_x_limit_matches_integral_over_latent_x():
    x, y, err = np.array([1.5, 0.0]), np.array([-0.9, 0.0]), np.full(2, 0.4)
    data, _ = _build_xlimit_data(x, y, np.array([True, False]), None, err, err,
                                 SplitNormal(), 201, (-5.0, 5.0))
    expected = quad(lambda t: norm.pdf(t, *HYPER)
                    * norm.pdf(y[0], A + B * t, np.hypot(0.4, SCATTER)), -5, 1.5)[0]
    assert _xlimit_log_like(A, B, SCATTER, data, HYPER) == pytest.approx(np.log(expected), abs=1e-3)


@pytest.mark.parametrize("low,high,scatter", [(0.3, 1.2, 0.7), (1.5, 0.2, 0.1), (0.5, 0.5, 2.0)])
def test_convolution_matches_direct_integral(low, high, scatter):
    def noise(e):
        return np.exp(split_normal_logpdf(e, 0.0, low, high))

    for r in (-2.0, -0.3, 0.0, 0.8, 2.5):
        def integral(fn):
            return sum(quad(lambda e: noise(e) * fn(r - e, 0, scatter), *lim, points=[np.clip(r, *lim)],
                            epsabs=1e-13, limit=200)[0] for lim in ((-15, 0), (0, 15)))
        residual = np.array([r])
        for ours, fn in ((_convolved_logpdf, norm.pdf), (_convolved_logcdf, norm.cdf),
                         (_convolved_logsf, norm.sf)):
            assert np.exp(ours(residual, low, high, scatter))[0] == pytest.approx(
                integral(fn), rel=1e-6)


@pytest.mark.parametrize("scatter", [0.0, 1e-6])
def test_convolution_without_scatter_is_split_normal(scatter):
    r = np.array([-1.0, -0.2, 0.4, 2.0])
    np.testing.assert_allclose(_convolved_logpdf(r, 0.4, 1.1, scatter),
                               split_normal_logpdf(r, 0.0, 0.4, 1.1), atol=1e-4)


def test_hierarchical_posterior_includes_x_prior():
    x, y, err = np.array([0.5, 2.0]), np.array([0.1, -2.0]), np.full(2, 0.4)
    latent = np.array([0.6, 1.8])
    args = (x, y, err, err, err, err, None, None, None, None)
    base = np.r_[A, B, SCATTER, latent]
    flat = log_probability_hierarchical(base, *args)
    bounds = ((-10, 10), (0, 10))
    full = log_probability_hierarchical(np.r_[base, HYPER], *args, x_prior_bounds=bounds)
    assert full - flat == pytest.approx(norm.logpdf(latent, *HYPER).sum())
    outside = np.r_[base, 1.0, -0.1]
    assert log_probability_hierarchical(outside, *args, x_prior_bounds=bounds) == -np.inf


def test_gaussian_x_prior_removes_slope_attenuation():
    rng = np.random.default_rng(5)
    n = 4000
    x_true = rng.uniform(0, 5, n)
    x = x_true + rng.normal(0, 0.8, n)
    y = 2 + 3 * x_true + rng.normal(0, 1.5, n) + rng.normal(0, 0.5, n)
    mix = precompute_mixtures(*(np.full(n, s) for s in (0.8, 0.8, 0.5, 0.5)))

    def slope(gaussian):
        def loss(p):
            hyper = (p[3], np.exp(p[4])) if gaussian else None
            return -_detection_log_like(p[0], p[1], np.exp(p[2]), x, y, mix, x_hyper=hyper)
        start = [2, 3, np.log(1.5)] + ([2.5, np.log(1.4)] if gaussian else [])
        return minimize(loss, start, method="Nelder-Mead", options=dict(maxiter=2000)).x[1]

    assert slope(False) < 2.7
    assert slope(True) == pytest.approx(3.0, abs=0.1)


@pytest.mark.parametrize("fit", FITTERS)
@pytest.mark.parametrize("x_prior", ["gaussian", "flat"])
def test_result_layout(fit, x_prior):
    x = np.arange(6.0)
    err = np.full(6, 0.2)
    r = fit(x, 1 + 2 * x, err, err, err, err, x_prior=x_prior, n_walkers=32, n_steps=60,
            burn_in=20, thin=2, show_progress=False, make_corner=False, random_seed=1)
    columns = 3 if fit is bayesian_regression else 9
    assert r["samples"].shape == (32 * 20, columns)
    if x_prior == "flat":
        assert r["x_prior_samples"] is None and r["n_dim"] == columns
    else:
        assert r["x_prior_samples"].shape == (32 * 20, 2) and r["n_dim"] == columns + 2
        assert np.all(r["x_prior_samples"][:, 1] > 0)


@pytest.mark.parametrize("fit", FITTERS)
def test_unknown_x_prior_is_rejected(fit):
    x = np.arange(4.0)
    with pytest.raises(ValueError, match="x_prior"):
        fit(x, x, x + 1, x + 1, x + 1, x + 1, x_prior="uniform")
