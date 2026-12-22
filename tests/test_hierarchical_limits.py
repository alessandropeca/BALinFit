"""X limits in the hierarchical fitter, and its split-normal functions."""

import numpy as np
import pytest
from scipy.integrate import quad

from BALinFit.bayes_linfit_hierarchical import (
    log_probability_hierarchical, split_normal_logcdf, split_normal_logpdf,
    split_normal_logsf,
)


@pytest.mark.parametrize("low,high", [(0.3, 1.2), (1.5, 0.2)])
def test_split_normal_tails_match_integral(low, high):
    def pdf(z):
        return np.exp(split_normal_logpdf(z, 0.0, low, high))

    for x in (-2.0, -0.4, 0.0, 0.7, 2.0):
        below = quad(pdf, -15, x, points=[min(x, 0.0)], limit=200)[0]
        assert np.exp(split_normal_logcdf(x, 0.0, low, high)) == pytest.approx(below, abs=1e-8)
        assert np.exp(split_normal_logsf(x, 0.0, low, high)) == pytest.approx(1 - below, abs=1e-8)


@pytest.mark.parametrize("limit", ["upper", "lower"])
def test_true_x_may_lie_far_beyond_a_limit(limit):
    x, y, err = np.array([0.0, 1.0]), np.array([0.0, 1.0]), np.full(2, 0.05)
    mask = np.array([True, False])
    masks = (mask, None) if limit == "upper" else (None, mask)
    sign = -1 if limit == "upper" else 1
    bounds = ((-50, 50), (0, 50))

    def log_prob(latent, x_prior_bounds=bounds):
        theta = np.r_[0.0, 1.0, 0.5, latent]
        if x_prior_bounds is not None:
            theta = np.r_[theta, 0.0, 2.0]
        return log_probability_hierarchical(theta, x, y, err, err, err, err, *masks, None, None,
                                            x_prior_bounds=x_prior_bounds)

    assert np.isfinite(log_prob([sign * 2.0, 1.0]))       # limit point, 40 errors beyond
    assert log_prob([0.0, 3.0]) == -np.inf                # detections stay bounded
    assert log_prob([sign * 2.0, 1.0], None) == -np.inf   # flat prior keeps the bound
