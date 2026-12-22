"""
BALinFit error-family and count-likelihood interfaces.

Two abstractions:

- ``AsymmetricError`` covers measurement-error models of the form
  ``observed = true + noise`` where the noise distribution can be
  asymmetric and parameterised by ``(sigma_low, sigma_high)``. Each
  implementation provides ``log_pdf``, ``log_cdf``, ``log_sf``, and
  ``mixture_approx`` for the marginalized fitter.

- ``CountLikelihood`` covers Y observations whose noise model is a
  count / positive-support distribution parameterised by a single rate
  derived from ``lambda = intercept + slope * X``. There is no
  ``y_err_lower`` / ``y_err_upper`` in this regime; the observation is
  the noisy sample itself.

The two abstractions are selected via ``error_dist=`` and
``y_likelihood=`` kwargs on ``bayesian_regression`` respectively.
"""

import numpy as np
from scipy.stats import chi2, norm, t as student_t
from scipy.special import gammainc, gammaln


# =============================================================================
# AsymmetricError base + implementations
# =============================================================================

class AsymmetricError:
    """Base class for split-style measurement-error families."""

    name = "asymmetric_error"

    def mixture_approx(self, sigma_low, sigma_high):
        """Gaussian mixture approximation used by the marginalized path.

        Parameters
        ----------
        sigma_low, sigma_high : ndarray, shape (n,)

        Returns
        -------
        weights, means, stds : ndarray, each shape (..., K)
        """
        raise NotImplementedError

    def log_pdf(self, x, mu, sigma_low, sigma_high):
        raise NotImplementedError

    def log_cdf(self, x, mu, sigma_low, sigma_high):
        raise NotImplementedError

    def log_sf(self, x, mu, sigma_low, sigma_high):
        raise NotImplementedError


def _split_components(sigma_low, sigma_high, mean_low_frac, mean_high_frac,
                      std_low_frac, std_high_frac):
    """Helper: build (weights, means, stds) arrays from moment-matching constants.

    Weights are the mass on each side of the mode (sigma_low/total, sigma_high/total).
    For the split-normal case, the choice
        mean_low_frac  = -sqrt(2/pi),     mean_high_frac = +sqrt(2/pi)
        std_low_frac   = sqrt(1 - 2/pi),  std_high_frac  = sqrt(1 - 2/pi)
    makes the mixture's first two moments match the true split-normal exactly:
        E[X]   = sqrt(2/pi) * (sigma_high - sigma_low)
        Var[X] = (1 - 2/pi) * (sigma_high - sigma_low)^2 + sigma_low * sigma_high.
    """
    sigma_low, sigma_high = np.broadcast_arrays(
        np.maximum(np.asarray(sigma_low, dtype=np.float64), 1e-10),
        np.maximum(np.asarray(sigma_high, dtype=np.float64), 1e-10),
    )

    symmetric = np.abs(sigma_low - sigma_high) < 1e-10
    w_low = sigma_low / (sigma_low + sigma_high)
    w_high = 1.0 - w_low

    weights = np.stack([
        np.where(symmetric, 1.0, w_low),
        np.where(symmetric, 0.0, w_high),
    ], axis=-1)
    means = np.stack([
        np.where(symmetric, 0.0, mean_low_frac * sigma_low),
        np.where(symmetric, 0.0, mean_high_frac * sigma_high),
    ], axis=-1)
    stds = np.stack([
        np.where(symmetric, sigma_low, std_low_frac * sigma_low),
        np.where(symmetric, sigma_low, std_high_frac * sigma_high),
    ], axis=-1)
    return weights, means, stds


def _scale_mixture(sigma_low, sigma_high, bin_weights, bin_variances):
    """Scale each split-normal component over bins of the variance mixture."""
    weights, means, stds = SplitNormal().mixture_approx(sigma_low, sigma_high)
    scales = np.sqrt(bin_variances)
    shape = weights.shape[:-1] + (len(scales) * weights.shape[-1],)
    weights = (weights[..., None, :] * bin_weights[:, None]).reshape(shape)
    means = (means[..., None, :] * scales[:, None]).reshape(shape)
    stds = (stds[..., None, :] * scales[:, None]).reshape(shape)
    return weights, means, stds


_BIN_EDGES = np.array([0.0, 0.4, 0.85, 0.99, 1.0])
_BIN_WEIGHTS = np.diff(_BIN_EDGES)


class SplitNormal(AsymmetricError):
    """Two-piece (split) normal distribution.

    The PDF is a Gaussian with one standard deviation for values below
    the mode and another for values above. Default error family.
    """

    name = "split_normal"
    _k = np.sqrt(2.0 / np.pi)        # ~0.7979 — moment-matched mean shift
    _c = np.sqrt(1.0 - 2.0 / np.pi)  # ~0.6028 — moment-matched per-side std

    def mixture_approx(self, sigma_low, sigma_high):
        return _split_components(sigma_low, sigma_high,
                                 mean_low_frac=-self._k,
                                 mean_high_frac=+self._k,
                                 std_low_frac=self._c,
                                 std_high_frac=self._c)

    def log_pdf(self, x, mu, sigma_low, sigma_high):
        sigma_low = np.asarray(sigma_low, dtype=np.float64)
        sigma_high = np.asarray(sigma_high, dtype=np.float64)
        residual = np.asarray(x, dtype=np.float64) - np.asarray(mu, dtype=np.float64)
        sigma = np.where(residual < 0, sigma_low, sigma_high)
        log_A = 0.5 * np.log(2.0 / np.pi) - np.log(sigma_low + sigma_high)
        return log_A - 0.5 * (residual / sigma) ** 2

    def log_cdf(self, x, mu, sigma_low, sigma_high):
        sigma_low = np.asarray(sigma_low, dtype=np.float64)
        sigma_high = np.asarray(sigma_high, dtype=np.float64)
        x = np.asarray(x, dtype=np.float64)
        mu = np.asarray(mu, dtype=np.float64)
        w_low = sigma_low / (sigma_low + sigma_high)
        w_high = sigma_high / (sigma_low + sigma_high)
        z_low = (x - mu) / sigma_low
        z_high = (x - mu) / sigma_high
        result = np.where(
            x < mu,
            w_low * 2.0 * norm.cdf(z_low),
            w_low + w_high * 2.0 * (norm.cdf(z_high) - 0.5),
        )
        return np.log(np.clip(result, 1e-300, 1.0))

    def log_sf(self, x, mu, sigma_low, sigma_high):
        sigma_low = np.asarray(sigma_low, dtype=np.float64)
        sigma_high = np.asarray(sigma_high, dtype=np.float64)
        x = np.asarray(x, dtype=np.float64)
        mu = np.asarray(mu, dtype=np.float64)
        w_low = sigma_low / (sigma_low + sigma_high)
        w_high = sigma_high / (sigma_low + sigma_high)
        z_low = (x - mu) / sigma_low
        z_high = (x - mu) / sigma_high
        # SF = 1 - CDF. For x<mu, CDF = 2 w_low Phi(z_low) so SF = 1 - 2 w_low Phi(z_low).
        # For x>=mu, CDF = w_low + 2 w_high (Phi(z_high) - 1/2) so SF = 2 w_high (1 - Phi(z_high))
        #                                                            = 2 w_high * sf(z_high).
        result = np.where(
            x < mu,
            1.0 - 2.0 * w_low * norm.cdf(z_low),
            2.0 * w_high * norm.sf(z_high),
        )
        return np.log(np.clip(result, 1e-300, 1.0))


class SplitStudentT(AsymmetricError):
    """Two-piece Student-t for outlier-robust regression.

    The Gaussian scale mixture is approximated with four variance bins.
    Only nu > 2 is supported because each bin uses its mean variance.
    """

    name = "split_student_t"

    def __init__(self, nu=5.0):
        if not np.isfinite(nu) or nu <= 2:
            raise ValueError("SplitStudentT requires nu > 2 for finite variance")
        self.nu = float(nu)
        # V = nu / chi-square(nu). The truncated first moment is analytic.
        thresholds = chi2.isf(_BIN_EDGES, self.nu)
        moments = self.nu / (self.nu - 2.0) * chi2.sf(thresholds, self.nu - 2.0)
        self._bin_variances = np.diff(moments) / _BIN_WEIGHTS

    def mixture_approx(self, sigma_low, sigma_high):
        return _scale_mixture(sigma_low, sigma_high, _BIN_WEIGHTS, self._bin_variances)

    def log_pdf(self, x, mu, sigma_low, sigma_high):
        sigma_low = np.asarray(sigma_low, dtype=np.float64)
        sigma_high = np.asarray(sigma_high, dtype=np.float64)
        residual = np.asarray(x, dtype=np.float64) - np.asarray(mu, dtype=np.float64)
        sigma = np.where(residual < 0, sigma_low, sigma_high)
        z = residual / sigma
        nu = self.nu
        log_const = (gammaln((nu + 1) / 2) - gammaln(nu / 2)
                     - 0.5 * np.log(nu * np.pi))
        log_kernel = -((nu + 1) / 2) * np.log1p(z ** 2 / nu)
        log_split = np.log(2.0) - np.log(sigma_low + sigma_high)
        return log_split + log_const + log_kernel

    def log_cdf(self, x, mu, sigma_low, sigma_high):
        sigma_low = np.asarray(sigma_low, dtype=np.float64)
        sigma_high = np.asarray(sigma_high, dtype=np.float64)
        x = np.asarray(x, dtype=np.float64)
        mu = np.asarray(mu, dtype=np.float64)
        w_low = sigma_low / (sigma_low + sigma_high)
        w_high = sigma_high / (sigma_low + sigma_high)
        z_low = (x - mu) / sigma_low
        z_high = (x - mu) / sigma_high
        result = np.where(
            x < mu,
            w_low * 2.0 * student_t.cdf(z_low, df=self.nu),
            w_low + w_high * 2.0 * (student_t.cdf(z_high, df=self.nu) - 0.5),
        )
        return np.log(np.clip(result, 1e-300, 1.0))

    def log_sf(self, x, mu, sigma_low, sigma_high):
        sigma_low = np.asarray(sigma_low, dtype=np.float64)
        sigma_high = np.asarray(sigma_high, dtype=np.float64)
        x = np.asarray(x, dtype=np.float64)
        mu = np.asarray(mu, dtype=np.float64)
        w_low = sigma_low / (sigma_low + sigma_high)
        w_high = sigma_high / (sigma_low + sigma_high)
        z_low = (x - mu) / sigma_low
        z_high = (x - mu) / sigma_high
        result = np.where(
            x < mu,
            1.0 - 2.0 * w_low * student_t.cdf(z_low, df=self.nu),
            2.0 * w_high * student_t.sf(z_high, df=self.nu),
        )
        return np.log(np.clip(result, 1e-300, 1.0))


class SplitLaplace(AsymmetricError):
    """Two-piece Laplace distribution (sharper peak, heavier tails).

    The Gaussian scale mixture is approximated with four variance bins.
    """

    name = "split_laplace"

    def __init__(self):
        # V is exponential with mean 2. Its truncated first moment is 2 P(2, V/2).
        scaled_thresholds = np.empty_like(_BIN_EDGES)
        scaled_thresholds[:-1] = -np.log1p(-_BIN_EDGES[:-1])
        scaled_thresholds[-1] = np.inf
        moments = 2.0 * gammainc(2.0, scaled_thresholds)
        self._bin_variances = np.diff(moments) / _BIN_WEIGHTS

    def mixture_approx(self, sigma_low, sigma_high):
        return _scale_mixture(sigma_low, sigma_high, _BIN_WEIGHTS, self._bin_variances)

    def log_pdf(self, x, mu, sigma_low, sigma_high):
        sigma_low = np.asarray(sigma_low, dtype=np.float64)
        sigma_high = np.asarray(sigma_high, dtype=np.float64)
        residual = np.asarray(x, dtype=np.float64) - np.asarray(mu, dtype=np.float64)
        sigma = np.where(residual < 0, sigma_low, sigma_high)
        log_A = -np.log(sigma_low + sigma_high)
        return log_A - np.abs(residual) / sigma

    def log_cdf(self, x, mu, sigma_low, sigma_high):
        sigma_low = np.asarray(sigma_low, dtype=np.float64)
        sigma_high = np.asarray(sigma_high, dtype=np.float64)
        x = np.asarray(x, dtype=np.float64)
        mu = np.asarray(mu, dtype=np.float64)
        w_low = sigma_low / (sigma_low + sigma_high)
        w_high = sigma_high / (sigma_low + sigma_high)
        # Laplace CDF: F(z) = 0.5 exp(z) for z<0, 1-0.5 exp(-z) for z>=0
        z_low = (x - mu) / sigma_low
        z_high = (x - mu) / sigma_high
        result = np.where(
            x < mu,
            w_low * np.exp(z_low),                   # 2 * 0.5 * exp(z)
            w_low + w_high * (1.0 - np.exp(-z_high)),
        )
        return np.log(np.clip(result, 1e-300, 1.0))

    def log_sf(self, x, mu, sigma_low, sigma_high):
        sigma_low = np.asarray(sigma_low, dtype=np.float64)
        sigma_high = np.asarray(sigma_high, dtype=np.float64)
        x = np.asarray(x, dtype=np.float64)
        mu = np.asarray(mu, dtype=np.float64)
        w_low = sigma_low / (sigma_low + sigma_high)
        w_high = sigma_high / (sigma_low + sigma_high)
        z_low = (x - mu) / sigma_low
        z_high = (x - mu) / sigma_high
        result = np.where(
            x < mu,
            w_low * (1.0 - np.exp(z_low)) + w_high,
            w_high * np.exp(-z_high),
        )
        return np.log(np.clip(result, 1e-300, 1.0))


class OutlierMixture(AsymmetricError):
    """Gaussian + broad-Gaussian outlier model (Hogg, Bovy & Lang 2010 §3).

    Naturally a 2-component Gaussian mixture, so the marginalized path is
    exact for this family. Symmetric — the asymmetry parameters are
    averaged into a single scale.

    Parameters
    ----------
    P_bad : float
        Outlier probability for each point.
    sigma_bad_factor : float
        Std of the outlier component as a multiple of the inlier std.
    """

    name = "outlier_mixture"

    def __init__(self, P_bad=0.1, sigma_bad_factor=5.0):
        if not 0 < P_bad < 1:
            raise ValueError("P_bad must be in (0, 1)")
        if sigma_bad_factor <= 1:
            raise ValueError("sigma_bad_factor must be > 1")
        self.P_bad = float(P_bad)
        self.sigma_bad_factor = float(sigma_bad_factor)

    def _sigma(self, sigma_low, sigma_high):
        sigma_low = np.maximum(np.asarray(sigma_low, dtype=np.float64), 1e-10)
        sigma_high = np.maximum(np.asarray(sigma_high, dtype=np.float64), 1e-10)
        return 0.5 * (sigma_low + sigma_high)

    def mixture_approx(self, sigma_low, sigma_high):
        sigma = self._sigma(sigma_low, sigma_high)
        n = sigma.shape[0] if sigma.ndim else 1
        weights = np.stack([
            np.full_like(sigma, 1.0 - self.P_bad),
            np.full_like(sigma, self.P_bad),
        ], axis=-1)
        means = np.stack([np.zeros_like(sigma), np.zeros_like(sigma)], axis=-1)
        stds = np.stack([sigma, sigma * self.sigma_bad_factor], axis=-1)
        return weights, means, stds

    def log_pdf(self, x, mu, sigma_low, sigma_high):
        sigma = self._sigma(sigma_low, sigma_high)
        residual = np.asarray(x, dtype=np.float64) - np.asarray(mu, dtype=np.float64)
        log_good = norm.logpdf(residual, loc=0.0, scale=sigma) + np.log(1.0 - self.P_bad)
        log_bad = norm.logpdf(residual, loc=0.0, scale=sigma * self.sigma_bad_factor) + np.log(self.P_bad)
        return np.logaddexp(log_good, log_bad)

    def log_cdf(self, x, mu, sigma_low, sigma_high):
        sigma = self._sigma(sigma_low, sigma_high)
        residual = np.asarray(x, dtype=np.float64) - np.asarray(mu, dtype=np.float64)
        log_good = norm.logcdf(residual / sigma) + np.log(1.0 - self.P_bad)
        log_bad = norm.logcdf(residual / (sigma * self.sigma_bad_factor)) + np.log(self.P_bad)
        return np.logaddexp(log_good, log_bad)

    def log_sf(self, x, mu, sigma_low, sigma_high):
        sigma = self._sigma(sigma_low, sigma_high)
        residual = np.asarray(x, dtype=np.float64) - np.asarray(mu, dtype=np.float64)
        log_good = norm.logsf(residual / sigma) + np.log(1.0 - self.P_bad)
        log_bad = norm.logsf(residual / (sigma * self.sigma_bad_factor)) + np.log(self.P_bad)
        return np.logaddexp(log_good, log_bad)


# =============================================================================
# CountLikelihood base + implementations
# =============================================================================

class CountLikelihood:
    """Base class for Y observation models with a single rate parameter.

    The rate is ``lambda = intercept + slope * X_true`` (in a link function;
    by default the identity link is used and ``lambda`` must be positive,
    which is enforced by rejecting samples with non-positive rate at any
    data point).

    Count likelihoods are experimental: fits can be strongly biased when the X
    distribution is far from Gaussian.

    Implementations provide ``log_likelihood(y, lam)``. They may also provide
    ``initial_rate(y)``, a typical positive rate used to start the sampler, and
    ``log_cdf(y, lam)`` and ``log_sf(y, lam)`` for Y censoring.
    """

    name = "count_likelihood"
    positive_rate_required = True

    def log_likelihood(self, y, lam):
        raise NotImplementedError

    def initial_rate(self, y):
        """Typical positive rate for the data, used to start the sampler."""
        mean = float(np.mean(y))
        return mean if mean > 0 else 0.5 / len(y)

    def log_cdf(self, y, lam):
        raise NotImplementedError

    def log_sf(self, y, lam):
        raise NotImplementedError


class Poisson(CountLikelihood):
    """Y ~ Poisson(lambda = intercept + slope * X_true).

    The observed Y must be a non-negative integer count.
    """

    name = "poisson"

    def log_likelihood(self, y, lam):
        y = np.asarray(y, dtype=np.float64)
        lam = np.asarray(lam, dtype=np.float64)
        return y * np.log(lam) - lam - gammaln(y + 1.0)

    def log_cdf(self, y, lam):
        from scipy.stats import poisson as sp_poisson
        return sp_poisson.logcdf(np.asarray(y), np.asarray(lam))

    def log_sf(self, y, lam):
        from scipy.stats import poisson as sp_poisson
        return sp_poisson.logsf(np.asarray(y), np.asarray(lam))


class Exponential(CountLikelihood):
    """Y ~ Exponential(rate = intercept + slope * X_true).

    The observed Y must be non-negative.
    """

    name = "exponential"

    def log_likelihood(self, y, lam):
        y = np.asarray(y, dtype=np.float64)
        lam = np.asarray(lam, dtype=np.float64)
        return np.log(lam) - lam * y

    def initial_rate(self, y):
        mean = float(np.mean(y))
        return 1.0 / mean if mean > 0 else 1.0

    def log_cdf(self, y, lam):
        y = np.asarray(y, dtype=np.float64)
        lam = np.asarray(lam, dtype=np.float64)
        # F(y) = 1 - exp(-lam y), so log F = log1mexp(-lam y)
        return np.log1p(-np.exp(-lam * y))

    def log_sf(self, y, lam):
        y = np.asarray(y, dtype=np.float64)
        lam = np.asarray(lam, dtype=np.float64)
        return -lam * y


# =============================================================================
# Module exports
# =============================================================================

__all__ = [
    "AsymmetricError",
    "SplitNormal",
    "SplitStudentT",
    "SplitLaplace",
    "OutlierMixture",
    "CountLikelihood",
    "Poisson",
    "Exponential",
]
