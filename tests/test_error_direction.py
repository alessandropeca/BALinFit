"""Error bars locate the truth relative to the observation: truth = obs +upper -lower."""

import numpy as np
import pytest

from BALinFit import (
    Poisson, bayesian_regression, bayesian_regression_hierarchical, precompute_mixtures,
)
from BALinFit.bayes_linfit_hierarchical import log_likelihood_hierarchical
from BALinFit.bayes_linfit_marginalized import _detection_log_like

SMALL, LARGE = 0.05, 1.0
X = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
SETTINGS = dict(n_walkers=32, n_steps=1500, burn_in=500, thin=5,
                prior_sigma_int=(0.0, 0.05), show_progress=False,
                make_corner=False, random_seed=3)
FITTERS = [bayesian_regression, bayesian_regression_hierarchical]


def errors(long_side):
    small, large = np.full(len(X), SMALL), np.full(len(X), LARGE)
    return (small, large) if long_side == "upper" else (large, small)


@pytest.mark.parametrize("fit", FITTERS)
@pytest.mark.parametrize("long_side,sign", [("upper", 1), ("lower", -1)])
def test_line_moves_toward_long_y_error(fit, long_side, sign):
    tiny = np.full(len(X), 0.01)
    r = fit(X, np.zeros(len(X)), tiny, tiny, *errors(long_side),
            prior_slope=(-0.01, 0.01), **SETTINGS)
    assert sign * r["intercept_median"] > 0.1


@pytest.mark.parametrize("fit", FITTERS)
@pytest.mark.parametrize("long_side,sign", [("upper", -1), ("lower", 1)])
def test_line_moves_toward_long_x_error(fit, long_side, sign):
    # y = a + x_true with y = x_obs, so a larger x_true needs a smaller a.
    tiny = np.full(len(X), 0.01)
    r = fit(X, X, *errors(long_side), tiny, tiny,
            prior_slope=(0.99, 1.01), **SETTINGS)
    assert sign * r["intercept_median"] > 0.1


def limit_log_like(fitter, level, limit, err_low, err_high):
    """Log-likelihood of a flat line at ``level`` given Y limits at zero."""
    y, tiny, mask = np.zeros(len(X)), np.full(len(X), 0.01), np.ones(len(X), dtype=bool)
    upper, lower = (mask, None) if limit == "upper" else (None, mask)
    if fitter == "marginalized":
        # The low-level likelihood takes the noise scales, as bayesian_regression passes them.
        mix = precompute_mixtures(tiny, tiny, err_high, err_low)
        return _detection_log_like(level, 0.0, 0.02, X, y, mix, upper, lower)
    theta = np.r_[level, 0.0, 0.02, X]
    return log_likelihood_hierarchical(theta, X, y, tiny, tiny, err_low, err_high,
                                       None, None, upper, lower, fitter == "exact")


@pytest.mark.parametrize("fitter", ["marginalized", "simplified", "exact"])
@pytest.mark.parametrize("limit,past,beyond", [("upper", 0.5, "upper"), ("lower", -0.5, "lower")])
def test_long_error_softens_y_limit(fitter, limit, past, beyond):
    # Going past a limit costs little only if the error on that side is long.
    inside = "lower" if beyond == "upper" else "upper"
    drop = {}
    for side in (beyond, inside):
        args = (limit, *errors(side))
        drop[side] = (limit_log_like(fitter, 0.0, *args)
                      - limit_log_like(fitter, past, *args)) / len(X)
    assert drop[inside] > drop[beyond] + 1


@pytest.mark.parametrize("long_side,sign", [("upper", 1), ("lower", -1)])
def test_marginalized_x_limit_points_use_y_direction(long_side, sign):
    tiny = np.full(len(X), 0.01)
    r = bayesian_regression(X, np.zeros(len(X)), tiny, tiny, *errors(long_side),
                            x_upper_limits=np.arange(len(X)) >= 2,
                            prior_slope=(-0.01, 0.01), **SETTINGS)
    assert sign * r["intercept_median"] > 0.1


def test_marginalized_x_limit_uses_x_direction():
    # Half the points are upper limits at x=2 whose y says the truth is near 2.8.
    # A long upper error allows that; a long lower error pulls the line instead.
    x = np.r_[X, np.full(6, 2.0)]
    y = np.r_[X, np.full(6, 2.8)]
    err, limits = np.full(12, 0.3), np.arange(12) >= 6
    intercepts = {}
    for side in ("upper", "lower"):
        low, high = (np.r_[np.full(6, 0.05), e] for e in errors(side))
        r = bayesian_regression(x, y, low, high, err, err, x_upper_limits=limits,
                                prior_slope=(0.99, 1.01), **SETTINGS)
        intercepts[side] = r["intercept_median"]
    assert intercepts["lower"] > intercepts["upper"] + 0.1


def test_count_fit_uses_same_x_direction():
    y = np.round(100 + 50 * X)
    intercepts = []
    for side in ("upper", "lower"):
        r = bayesian_regression(X, y, *errors(side), y_likelihood=Poisson(),
                                prior_intercept=(0, 300), prior_slope=(49.9, 50.1),
                                **SETTINGS)
        intercepts.append(r["intercept_median"])
    assert intercepts[0] < intercepts[1] - 10
