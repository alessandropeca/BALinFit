"""Unit tests for BALinFit v0.5 features.

Covers:
- All AsymmetricError families: normalisation, CDF/SF consistency, mixture moments.
- Parameter recovery for the marginalized fitter under each family.
- X upper- and lower-limit handling in the marginalized path.
- Half-Cauchy sigma_int prior.
- Count likelihoods (smoke + basic recovery, with relaxed tolerances).
"""

import warnings
import numpy as np
import pytest
from scipy.integrate import quad

from BALinFit import (
    bayesian_regression,
    SplitNormal, SplitStudentT, SplitLaplace, OutlierMixture,
    Poisson, Exponential,
)
from BALinFit.distributions import AsymmetricError

warnings.filterwarnings("ignore")

ASYM_FAMILIES = [
    SplitNormal(),
    SplitStudentT(nu=6),
    SplitLaplace(),
    OutlierMixture(P_bad=0.15, sigma_bad_factor=4.0),
]


# ---------------------------------------------------------------------------
# Distribution properties
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dist", ASYM_FAMILIES)
def test_pdf_integrates_to_one(dist):
    mu, sl, sh = 0.5, 0.8, 2.0
    I, _ = quad(lambda z: np.exp(dist.log_pdf(np.array([z]), mu, sl, sh)[0]),
                -200, 200, limit=200)
    assert abs(I - 1.0) < 1e-3, f"{dist.name} PDF integrates to {I}"


@pytest.mark.parametrize("dist", ASYM_FAMILIES)
def test_cdf_sf_complement(dist):
    mu, sl, sh = 0.0, 1.0, 3.0
    xs = np.array([-3.0, -0.5, 0.0, 1.0, 5.0])
    cdf = np.exp(dist.log_cdf(xs, mu, sl, sh))
    sf = np.exp(dist.log_sf(xs, mu, sl, sh))
    np.testing.assert_allclose(cdf + sf, 1.0, atol=1e-6,
                               err_msg=f"{dist.name} CDF+SF != 1")


@pytest.mark.parametrize("dist", ASYM_FAMILIES)
def test_mixture_weights_sum_to_one(dist):
    sl = np.array([0.5, 1.0, 2.0])
    sh = np.array([1.0, 1.0, 0.5])
    w, m, s = dist.mixture_approx(sl, sh)
    np.testing.assert_allclose(w.sum(axis=-1), 1.0, atol=1e-10)


# ---------------------------------------------------------------------------
# End-to-end recovery
# ---------------------------------------------------------------------------

def _make_split_data(n=40, intercept=2.0, slope=1.5, sigma_int=0.3, seed=42):
    rng = np.random.default_rng(seed)
    x_true = np.linspace(0, 5, n)
    y_true = intercept + slope * x_true + rng.normal(0, sigma_int, n)
    xel = np.abs(rng.normal(0.08, 0.02, n))
    xeh = np.abs(rng.normal(0.20, 0.04, n))
    yel = np.abs(rng.normal(0.10, 0.02, n))
    yeh = np.abs(rng.normal(0.25, 0.05, n))
    # truth = observed + error, so the noise is subtracted
    x_obs = np.array([x_true[i] - (-abs(rng.normal(0, xel[i])) if rng.random() < xel[i]/(xel[i]+xeh[i])
                                   else abs(rng.normal(0, xeh[i])))
                      for i in range(n)])
    y_obs = np.array([y_true[i] - (-abs(rng.normal(0, yel[i])) if rng.random() < yel[i]/(yel[i]+yeh[i])
                                   else abs(rng.normal(0, yeh[i])))
                      for i in range(n)])
    return x_obs, y_obs, xel, xeh, yel, yeh


@pytest.mark.parametrize("dist", ASYM_FAMILIES)
def test_marginalized_recovers_truth(dist):
    x, y, xel, xeh, yel, yeh = _make_split_data()
    r = bayesian_regression(
        x, y, xel, xeh, yel, yeh,
        error_dist=dist,
        n_walkers=32, n_steps=2000, burn_in=500,
        show_progress=False, make_corner=False, random_seed=42,
    )
    # Each parameter should land within 3 of its reported sigma -- a soft
    # check that accommodates the approximate nature of the mixture for
    # heavy-tailed families.
    for name, truth, lo_key, hi_key in [
        ("intercept", 2.0, "intercept_err_lower", "intercept_err_upper"),
        ("slope", 1.5, "slope_err_lower", "slope_err_upper"),
    ]:
        med = r[f"{name}_median"]
        scale = max(r[lo_key], r[hi_key])
        assert abs(med - truth) < 3 * scale, \
            f"{dist.name} {name}: med={med}, truth={truth}, sigma~{scale}"


def test_x_upper_limit_recovers_truth():
    x, y, xel, xeh, yel, yeh = _make_split_data()
    x_ul = np.zeros(len(x), dtype=bool)
    x_ul[-3:] = True
    r = bayesian_regression(
        x, y, xel, xeh, yel, yeh,
        x_upper_limits=x_ul,
        n_walkers=32, n_steps=2000, burn_in=500,
        show_progress=False, make_corner=False, random_seed=42,
    )
    assert abs(r["slope_median"] - 1.5) < 0.3
    assert abs(r["intercept_median"] - 2.0) < 0.6


def test_x_lower_limit_recovers_truth():
    x, y, xel, xeh, yel, yeh = _make_split_data()
    x_ll = np.zeros(len(x), dtype=bool)
    x_ll[:3] = True
    r = bayesian_regression(
        x, y, xel, xeh, yel, yeh,
        x_lower_limits=x_ll,
        n_walkers=32, n_steps=2000, burn_in=500,
        show_progress=False, make_corner=False, random_seed=42,
    )
    assert abs(r["slope_median"] - 1.5) < 0.3
    assert abs(r["intercept_median"] - 2.0) < 0.6


def test_half_cauchy_prior_runs():
    x, y, xel, xeh, yel, yeh = _make_split_data()
    r = bayesian_regression(
        x, y, xel, xeh, yel, yeh,
        prior_sigma_int=("half_cauchy", 1.0),
        n_walkers=32, n_steps=1000, burn_in=300,
        show_progress=False, make_corner=False, random_seed=42,
    )
    assert 0 < r["sigma_int_median"] < 1.0


def test_count_likelihood_poisson_smoke():
    rng = np.random.default_rng(0)
    n = 80
    x_true = np.linspace(0.5, 5, n)
    alpha, beta = 2.0, 3.0
    lam = alpha + beta * x_true
    y = rng.poisson(lam).astype(float)
    x_obs = x_true + rng.normal(0, 0.05, n)
    xel = np.full(n, 0.04)
    xeh = np.full(n, 0.10)
    r = bayesian_regression(
        x_obs, y, xel, xeh,
        y_likelihood=Poisson(),
        prior_intercept=(0, 20), prior_slope=(0, 20),
        n_walkers=32, n_steps=2000, burn_in=500,
        show_progress=False, make_corner=False, random_seed=0,
    )
    # Loose recovery — Poisson + X errors is genuinely noisy
    assert abs(r["slope_median"] - beta) < 0.8
    assert abs(r["intercept_median"] - alpha) < 1.5


def test_invalid_error_dist_raises():
    x, y, xel, xeh, yel, yeh = _make_split_data(n=10)
    with pytest.raises(TypeError):
        bayesian_regression(x, y, xel, xeh, yel, yeh, error_dist="split_normal")


def test_count_y_likelihood_requires_no_y_err():
    """y_err_lower / y_err_upper should not be required when y_likelihood is set."""
    rng = np.random.default_rng(0)
    n = 30
    x_true = np.linspace(0.5, 3, n)
    y = rng.poisson(2.0 + 1.0 * x_true).astype(float)
    x_obs = x_true + rng.normal(0, 0.05, n)
    xel = np.full(n, 0.04)
    xeh = np.full(n, 0.10)
    # No y_err passed
    r = bayesian_regression(
        x_obs, y, xel, xeh,
        y_likelihood=Poisson(),
        prior_intercept=(0, 20), prior_slope=(0, 20),
        n_walkers=32, n_steps=500, burn_in=100,
        show_progress=False, make_corner=False, random_seed=0,
    )
    assert r["y_likelihood_name"] == "poisson"
