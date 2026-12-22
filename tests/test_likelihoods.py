"""Tests for marginalized mixture and censored likelihoods."""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import log_ndtr
from scipy.stats import norm, poisson

from BALinFit import (
    Exponential, Poisson, SplitLaplace, SplitNormal, SplitStudentT,
    bayesian_regression, precompute_mixtures,
)
from BALinFit.bayes_linfit_marginalized import (
    _build_xlimit_data, _count_log_like, _detection_log_like,
    _gaussian_component_log_prob, _latent_x_given_obs,
    _xlimit_log_like,
)


@pytest.mark.parametrize("family", [SplitNormal(), SplitStudentT(), SplitLaplace()])
def test_detection_with_any_number_of_components(family):
    x = np.array([0.2, 1.5])
    y = np.array([0.3, 0.8])
    lo = np.array([0.2, 0.3])
    hi = np.array([0.7, 0.5])
    mix = precompute_mixtures(lo, hi, lo, hi, family)
    assert mix["x_weights"].shape[1] == (2 if isinstance(family, SplitNormal) else 8)
    a, b, scatter = 0.4, -0.6, 0.25
    expected = []
    for i in range(len(x)):
        mean = a + b * (x[i] - mix["x_means"][i, :, None]) + mix["y_means"][i, None, :]
        std = np.sqrt((b * mix["x_stds"][i, :, None]) ** 2
                      + mix["y_stds"][i, None, :] ** 2 + scatter ** 2)
        weights = mix["x_weights"][i, :, None] * mix["y_weights"][i, None, :]
        expected.append(np.log(np.sum(weights * norm.pdf(y[i], mean, std))))
    assert _detection_log_like(a, b, scatter, x, y, mix) == pytest.approx(sum(expected))


def test_mixed_x_and_y_limits_match_normal_probabilities():
    x = np.array([0., 2., 1., 1.5, .5, 2.5])
    y = np.array([.2, -.4, .3, .7, .9, 1.2])
    x_upper = np.array([True, False, False, False, False, False])
    x_lower = np.array([False, True, False, False, False, False])
    y_upper = np.array([True, False, True, False, False, False])
    y_lower = np.array([False, True, False, True, False, False])
    err = np.full(len(x), .6)
    data, xlim = _build_xlimit_data(
        x, y, x_upper, x_lower, err, err, SplitNormal(), 21, (-3., 5.),
        y_upper, y_lower,
    )
    mix = precompute_mixtures(err[~xlim], err[~xlim], err[~xlim], err[~xlim])
    a, scatter = .1, .8
    actual = _detection_log_like(
        a, 0., scatter, x[~xlim], y[~xlim], mix,
        y_upper[~xlim], y_lower[~xlim],
    ) + _xlimit_log_like(a, 0., scatter, data)
    terms = np.where(y_upper, norm.logcdf(y, a, 1.),
                     np.where(y_lower, norm.logsf(y, a, 1.), norm.logpdf(y, a, 1.)))
    expected = np.sum(terms) + np.log(3.) + np.log(3.)
    assert actual == pytest.approx(expected, abs=1e-12)


def test_extreme_censoring_uses_stable_log_probabilities():
    y = np.array([-40., 40.])
    mean = np.zeros((2, 1, 1))
    upper = np.array([True, False])
    lower = np.array([False, True])
    actual = _gaussian_component_log_prob(y, mean, np.ones_like(mean), upper, lower)
    np.testing.assert_allclose(actual[:, 0, 0], [log_ndtr(-40.), log_ndtr(-40.)])


def test_x_window_expands_and_intersects_limits():
    x = np.array([-10., 0., 1., 12.])
    err = np.ones(4)
    upper = np.array([True, False, False, False])
    lower = np.array([False, False, False, True])
    args = (x, x, upper, lower, err, err, SplitNormal(), 3)
    data, _ = _build_xlimit_data(*args, None)
    np.testing.assert_allclose(data["x_nodes"][:, [0, -1]], [[-11., -10.], [12., 13.]])
    np.testing.assert_allclose(np.exp(data["log_w_quad"]).sum(axis=1), [1., 1.])

    x = np.array([5., 0., 1., -5.])
    data, _ = _build_xlimit_data(
        x, x, upper, lower, err, err, SplitNormal(), 3, (-2., 2.),
    )
    np.testing.assert_allclose(data["x_nodes"][:, [0, -1]], [[-2., 2.], [-2., 2.]])


@pytest.mark.parametrize("bounds", [(0., 0.), (2., 1.), (-np.inf, 1.), (0., np.nan), (1.,)])
def test_invalid_x_window(bounds):
    x = np.array([0., 1.])
    err = np.ones(2)
    with pytest.raises(ValueError, match="x_quad_range"):
        _build_xlimit_data(x, x, np.array([True, False]), None,
                           err, err, SplitNormal(), 3, bounds)


def test_empty_interval_and_invalid_node_count():
    x = np.array([-3., 1.])
    err = np.ones(2)
    upper = np.array([True, False])
    args = (x, x, upper, None, err, err, SplitNormal())
    with pytest.raises(ValueError, match="no interval"):
        _build_xlimit_data(*args, 3, (-2., 2.))
    with pytest.raises(ValueError, match="x_quad_n"):
        _build_xlimit_data(*args, 1, None)


def test_poisson_symmetric_x_error_changes_likelihood():
    x = np.array([1.])
    y = np.array([0.])
    narrow = np.array([.1])
    wide = np.array([.6])
    values = []
    for err in (narrow, wide):
        mix = precompute_mixtures(err, err, err, err)
        values.append(_count_log_like(3., .75, y, Poisson(), _latent_x_given_obs(x, mix)))
    assert values[1] > values[0]
    assert values[1] == pytest.approx(-(3. + .75) + .5 * (.75 * .6) ** 2, abs=1e-10)


def test_count_asymmetric_error_sign_matches_numerical_integral():
    x = np.array([1.25])
    y = np.array([2.])
    mix = precompute_mixtures([.2], [.8], [.1], [.1])
    actual = _count_log_like(8., .75, y, Poisson(), _latent_x_given_obs(x, mix))

    def integrate(sign):
        total = 0.
        for w, m, s in zip(mix["x_weights"][0], mix["x_means"][0], mix["x_stds"][0]):
            center = x[0] + sign * m
            def integrand(z):
                rate = 8. + .75 * (center + s * z)
                return norm.pdf(z) * poisson.pmf(y[0], rate) if rate > 0 else 0.
            lower = max((-8. / .75 - center) / s, -12.)
            total += w * quad(integrand, lower, 12., epsabs=1e-12)[0]
        return np.log(total)

    assert actual == pytest.approx(integrate(-1), abs=1e-9)
    assert abs(actual - integrate(1)) > .01


def test_negative_rates_have_zero_probability():
    # Zero counts with rate ~ N(a, 1): the integral over positive rates is analytic.
    x = np.array([0.])
    latent_x = (np.zeros((1, 1)), np.zeros((1, 1)), np.ones((1, 1)))
    for a in (-3., .34, .35, .36, 1., 5.):
        for slope in (1., -1.):
            actual = _count_log_like(a, slope, x, Poisson(), latent_x)
            assert actual == pytest.approx(.5 - a + log_ndtr(a - 1.), abs=1e-8)
    assert _count_log_like(-100., 0., x, Poisson(), latent_x) == -np.inf


def test_count_likelihood_resolves_large_counts():
    # The Poisson peak is much narrower than the rate distribution.
    y, center, width = 10000., 8000., 3000.
    latent_x = (np.zeros((1, 1)), np.full((1, 1), center), np.full((1, 1), width))
    expected = quad(lambda r: poisson.pmf(y, r) * norm.pdf(r, center, width),
                    8800, 11200, points=[y], epsabs=0, epsrel=1e-11, limit=200)[0]
    actual = _count_log_like(0., 1., np.array([y]), Poisson(), latent_x)
    assert actual == pytest.approx(np.log(expected), abs=1e-7)


def test_count_fit_starts_when_the_straight_line_goes_negative():
    x, err = np.arange(5.), np.full(5, .01)
    r = bayesian_regression(x, [0, 0, 0, 0, 10], err, err, y_likelihood=Poisson(),
                            n_steps=1500, burn_in=500, show_progress=False, make_corner=False,
                            random_seed=1)
    a, b = r["samples"][:, 0], r["samples"][:, 1]
    assert np.all(a + 4 * b > 0)
    assert 2 < np.median(a + 4 * b) < 12


@pytest.mark.parametrize("key", ["x_upper_limits", "x_lower_limits",
                                 "y_upper_limits", "y_lower_limits"])
def test_count_limits_are_rejected(key):
    x = np.array([0., 1.])
    with pytest.raises(ValueError, match="limits"):
        bayesian_regression(x, [1., 2.], x + 1, x + 1, y_likelihood=Poisson(),
                            **{key: [True, False]})


@pytest.mark.parametrize("family,y,message", [
    (Poisson(), [-1., 2.], "non-negative integers"),
    (Poisson(), [1.5, 2.], "non-negative integers"),
    (Exponential(), [-.1, 2.], "non-negative"),
    (Poisson(), [np.inf, 2.], "finite"),
])
def test_invalid_count_observations(family, y, message):
    x = np.array([0., 1.])
    with pytest.raises(ValueError, match=message):
        bayesian_regression(x, y, x + 1, x + 1, y_likelihood=family)
