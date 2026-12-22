"""
BALinFit: Bayesian Linear Regression with Marginalized Latent Variables.

This module fits ``Y = intercept + slope * X`` with:

- Pluggable asymmetric measurement error families via ``error_dist=`` (see
  ``BALinFit.distributions``: SplitNormal, SplitStudentT, SplitLaplace,
  OutlierMixture). Each family supplies a Gaussian mixture
  approximation that lets the latent X_true be integrated out analytically
  for detection points.
- Pluggable count/positive-Y observation models via ``y_likelihood=``
  (Poisson, Exponential). When set, ``y_err_lower`` / ``y_err_upper``
  are ignored and ``Y`` is treated as the noisy observation itself with
  rate ``lambda = intercept + slope * X_true``.
- Asymmetric upper / lower limits in both X and Y. Y limits are handled
  with the standard censored-likelihood construction (log CDF / log SF
  of the convolved Gaussian mixture). X limits are treated the same way,
  including that point's X error, through the joint Gaussian distribution of
  observed X and Y. With ``x_prior="flat"`` they are instead exact bounds on
  X_true, integrated by quadrature over a bounded interval.
- A Gaussian prior on latent X_true whose mean and width are fitted with the
  line (``x_prior="gaussian"``, the default). A flat prior ignores that the
  X values come from a finite range and biases the slope toward zero.
- An intrinsic-scatter parameter ``sigma_int`` with either a uniform or a
  half-Cauchy hyperprior (Gelman 2006).
"""

import numpy as np
from scipy.special import logsumexp, log_ndtr, ndtr, owens_t
import emcee
import warnings

from .bayes_linfit_hierarchical import (
    _draw_in_bounds, _prior_bounds, _initialize_globals, _prepare_walkers, _validate_mcmc,
    _x_prior_bounds, _initialize_x_prior, _log_prior_x_hyper,
)
from .distributions import (
    AsymmetricError,
    SplitNormal,
    CountLikelihood,
    Poisson,
    Exponential,
)


# =============================================================================
# Mixture precomputation
# =============================================================================

def precompute_mixtures(x_err_low, x_err_high, y_err_low, y_err_high,
                        error_dist=None):
    """Precompute the Gaussian-mixture approximation per point.

    The scales describe the noise ``observed - true``. This is the mirror image
    of a reported error bar, so ``bayesian_regression`` passes the upper error
    as the low scale and the lower error as the high scale.
    Component arrays have shape (n_data, n_components) for X and Y.
    ``error_dist`` defaults to ``SplitNormal()``.
    """
    if error_dist is None:
        error_dist = SplitNormal()

    n_data = len(x_err_low)
    x_err_low = np.maximum(np.asarray(x_err_low, dtype=np.float64), 1e-10)
    x_err_high = np.maximum(np.asarray(x_err_high, dtype=np.float64), 1e-10)
    y_err_low = np.maximum(np.asarray(y_err_low, dtype=np.float64), 1e-10)
    y_err_high = np.maximum(np.asarray(y_err_high, dtype=np.float64), 1e-10)

    x_w, x_m, x_s = error_dist.mixture_approx(x_err_low, x_err_high)
    y_w, y_m, y_s = error_dist.mixture_approx(y_err_low, y_err_high)

    return {
        'x_weights': x_w,
        'x_log_weights': _log_weights(x_w),
        'x_means': x_m,
        'x_stds': x_s,
        'y_weights': y_w,
        'y_log_weights': _log_weights(y_w),
        'y_means': y_m,
        'y_stds': y_s,
        'n_data': n_data,
    }


# Backwards-compatible aliases ------------------------------------------------

def precompute_mixtures_vectorized(x_err_low, x_err_high, y_err_low, y_err_high):
    """Backwards-compatible alias of ``precompute_mixtures`` using SplitNormal."""
    return precompute_mixtures(x_err_low, x_err_high, y_err_low, y_err_high)


def fit_gaussian_mixture(sigma_low, sigma_high):
    """Backwards-compatible scalar wrapper that returns SplitNormal's mixture."""
    sigma_low_arr = np.atleast_1d(np.asarray(sigma_low, dtype=np.float64))
    sigma_high_arr = np.atleast_1d(np.asarray(sigma_high, dtype=np.float64))
    w, m, s = SplitNormal().mixture_approx(sigma_low_arr, sigma_high_arr)
    return {'weights': w[0], 'means': m[0], 'stds': s[0]}


# =============================================================================
# Log-likelihood pieces
# =============================================================================

def _log_weights(weights):
    """Take logs of mixture weights, preserving zero mass as -inf."""
    result = np.full_like(weights, -np.inf, dtype=np.float64)
    np.log(weights, out=result, where=weights > 0)
    return result


def _gaussian_component_log_prob(y_obs, mean, std,
                                 y_upper_mask=None, y_lower_mask=None):
    """Evaluate Gaussian densities or censored probabilities.

    The first axis indexes observations and remaining axes index components
    or quadrature nodes. Masks refer to the observation axis.
    """
    shape = (len(y_obs),) + (1,) * (mean.ndim - 1)
    z = (y_obs.reshape(shape) - mean) / std
    result = -0.5 * np.log(2.0 * np.pi) - np.log(std) - 0.5 * z ** 2
    if y_upper_mask is not None and np.any(y_upper_mask):
        result = np.where(y_upper_mask.reshape(shape), log_ndtr(z), result)
    if y_lower_mask is not None and np.any(y_lower_mask):
        result = np.where(y_lower_mask.reshape(shape), log_ndtr(-z), result)
    return result


def _latent_x_given_obs(x_obs, mixtures, x_hyper=None):
    """Gaussian components of X_true given X_obs, shape (n_data, n_components).

    Returns log weights, means and standard deviations. ``x_hyper`` is the
    ``(mean, std)`` of the Gaussian prior on X_true, or None for a flat prior.
    With a Gaussian prior the weights include the density of X_obs.
    """
    log_w = mixtures['x_log_weights']
    mean = x_obs[:, None] - mixtures['x_means']
    std = mixtures['x_stds']
    if x_hyper is None:
        return log_w, mean, std
    mu, tau = x_hyper
    total_var = tau ** 2 + std ** 2
    log_w = (log_w - 0.5 * np.log(2.0 * np.pi * total_var)
             - 0.5 * (mean - mu) ** 2 / total_var)
    shrink = tau ** 2 / total_var
    return log_w, mu + shrink * (mean - mu), std * np.sqrt(shrink)


def _detection_log_like(intercept, slope, sigma_int,
                        x_obs, y_obs, mixtures,
                        y_upper_mask=None, y_lower_mask=None, x_hyper=None):
    """Vectorized likelihood for X detections and Y detections or limits.

    Each X/Y Gaussian component pair is convolved with intrinsic scatter.
    The same convolved distribution supplies the density, CDF or SF.
    """
    n_data = mixtures['n_data']
    if n_data == 0:
        return 0.0

    x_log_w, x_m, x_s = _latent_x_given_obs(x_obs, mixtures, x_hyper)
    y_m, y_s = (mixtures['y_' + key] for key in ('means', 'stds'))
    log_w = x_log_w[:, :, None] + mixtures['y_log_weights'][:, None, :]
    mean = intercept + slope * x_m[:, :, None] + y_m[:, None, :]
    std = np.sqrt((slope * x_s[:, :, None]) ** 2
                  + y_s[:, None, :] ** 2 + sigma_int ** 2)
    log_prob = _gaussian_component_log_prob(y_obs, mean, std,
                                              y_upper_mask, y_lower_mask)
    return float(np.sum(logsumexp(log_w + log_prob, axis=(1, 2))))


def _xlimit_log_like(intercept, slope, sigma_int, xlim_data):
    """X-limit likelihood for a flat X prior, by trapezoidal quadrature.

    The limits are exact bounds on X_true; X errors are not used.
    """
    if xlim_data is None or xlim_data['n_xlim'] == 0:
        return 0.0

    x_nodes = xlim_data['x_nodes']
    mean = (intercept + slope * x_nodes[:, :, None]
            + xlim_data['y_means'][:, None, :])
    std = np.sqrt(xlim_data['y_stds'][:, None, :] ** 2 + sigma_int ** 2)
    log_prob = _gaussian_component_log_prob(
        xlim_data['y_obs'], mean, std,
        xlim_data.get('y_upper_mask'), xlim_data.get('y_lower_mask'),
    )
    log_terms = (xlim_data['log_w_quad'][:, :, None]
                 + xlim_data['y_log_weights'][:, None, :] + log_prob)
    return float(np.sum(logsumexp(log_terms, axis=(1, 2))))


_GAUSS_NODES, _GAUSS_WEIGHTS = np.polynomial.legendre.leggauss(40)


def _log_integral(log_f, lower, upper, passes):
    """Log of the integral of exp(log_f(z)) between arrays of finite limits.

    ``log_f`` takes nodes on a new last axis. Each pass before the last narrows the
    interval to the nodes that contribute, so narrow peaks are resolved. Empty
    intervals give -inf.
    """
    for remaining in range(passes - 1, -1, -1):
        half = 0.5 * (upper - lower)
        nodes = lower[..., None] + half[..., None] * (1.0 + _GAUSS_NODES)
        values = log_f(nodes)
        top = np.max(values, axis=-1, keepdims=True)
        if remaining == 0:
            break
        keep = values > top - 40.0
        first = np.argmax(keep, axis=-1)
        last = keep.shape[-1] - 1 - np.argmax(keep[..., ::-1], axis=-1)
        edges = np.concatenate([lower[..., None], nodes, upper[..., None]], axis=-1)
        lower = np.take_along_axis(edges, first[..., None], axis=-1)[..., 0]
        upper = np.take_along_axis(edges, last[..., None] + 2, axis=-1)[..., 0]
    with np.errstate(divide='ignore'):
        top = np.where(np.isfinite(top), top, 0.0)
        return top[..., 0] + np.log(half * (np.exp(values - top) @ _GAUSS_WEIGHTS))


def _log_bivariate_normal_cdf(h, k, rho, root=None):
    """Log P(Z1 < h, Z2 < k) for standard normals with correlation rho.

    Uses Owen's (1956) formula, and direct integration in the tails where that
    formula loses precision. ``root`` is sqrt(1 - rho**2); pass it when rho is
    too close to one to compute it accurately.
    """
    if root is None:
        root = np.sqrt((1.0 - rho) * (1.0 + rho))
    h, k, rho, root = np.broadcast_arrays(*(np.asarray(v, dtype=float)
                                            for v in (h, k, rho, root)))
    # Owen's slopes divide by h and k; a tiny offset gives the correct limit at zero.
    h = np.where(h == 0, 1e-300, h)
    k = np.where(k == 0, 1e-300, k)
    with np.errstate(over='ignore'):
        prob = (0.5 * (ndtr(h) + ndtr(k))
                - owens_t(h, (k - rho * h) / (h * root))
                - owens_t(k, (h - rho * k) / (k * root))
                - np.where((h > 0) == (k > 0), 0.0, 0.5))
    tail = ~(prob > 1e-9)
    result = np.asarray(np.log(np.where(tail, 1.0, np.minimum(prob, 1.0))))
    if np.any(tail):
        h, k, rho, root = h[tail], k[tail], rho[tail], root[tail]
        # The integrand over Z1 decays at least as fast as a unit normal from its peak.
        peak = np.minimum(h, np.where(k < 0, rho * k, 0.0))

        def log_f(z):
            return (-0.5 * np.log(2.0 * np.pi) - 0.5 * z ** 2
                    + log_ndtr((k[:, None] - rho[:, None] * z) / root[:, None]))

        # Split where the second factor switches on, which is abrupt when rho is near one.
        lower, upper = peak - 9.0, np.minimum(h, peak + 9.0)
        with np.errstate(divide='ignore', over='ignore'):
            split = np.clip(np.where(rho == 0, 0.0, k / rho), lower, upper)
        result[tail] = np.logaddexp(_log_integral(log_f, lower, split, passes=5),
                                    _log_integral(log_f, split, upper, passes=5))
    return result


def _xlimit_gaussian_log_like(intercept, slope, sigma_int, limits, x_hyper):
    """Likelihood of X-limit points under the Gaussian X prior, in closed form.

    An upper limit contributes P(X_obs < limit, Y) and a lower limit
    P(X_obs > limit, Y). For each pair of mixture components, observed X and Y
    are jointly Gaussian, so X errors, intrinsic scatter and the X prior are all
    included exactly.
    """
    if limits is None:
        return 0.0
    mu, tau = x_hyper
    mix = limits['mixtures']
    x_m, x_s = mix['x_means'][:, :, None], mix['x_stds'][:, :, None]
    y_m, y_s = mix['y_means'][:, None, :], mix['y_stds'][:, None, :]
    x_sd = np.hypot(tau, x_s)
    y_noise = np.hypot(y_s, sigma_int)
    y_sd = np.hypot(slope * tau, y_noise)
    rho = slope * tau ** 2 / (x_sd * y_sd)
    # sqrt(1 - rho**2), written so that it stays accurate when rho rounds to one.
    root = np.hypot(tau * y_noise, x_s * y_sd) / (x_sd * y_sd)

    # Signs turn P(X > limit) into the CDF of the reflected variable.
    x_sign = np.where(limits['x_upper'], 1.0, -1.0)[:, None, None]
    x_z = x_sign * (limits['x_obs'][:, None, None] - mu - x_m) / x_sd
    y_z = (limits['y_obs'][:, None, None] - intercept - slope * mu - y_m) / y_sd
    rho = x_sign * rho

    log_prob = (-0.5 * np.log(2.0 * np.pi) - np.log(y_sd) - 0.5 * y_z ** 2
                + log_ndtr((x_z - rho * y_z) / root))
    for mask, y_sign in ((limits['y_upper'], 1.0), (limits['y_lower'], -1.0)):
        if mask is not None and np.any(mask):
            log_prob = np.where(mask[:, None, None],
                                _log_bivariate_normal_cdf(x_z, y_sign * y_z,
                                                          y_sign * rho, root),
                                log_prob)
    log_w = mix['x_log_weights'][:, :, None] + mix['y_log_weights'][:, None, :]
    return float(np.sum(logsumexp(log_w + log_prob, axis=(1, 2))))


def _count_log_like(intercept, slope, y_obs, y_likelihood, latent_x):
    """Marginalize the rate over X errors by numerical integration.

    ``latent_x`` holds the components from ``_latent_x_given_obs``. For likelihoods
    that need a positive rate, only positive rates are integrated, so the rest of
    the X distribution contributes zero probability. Intrinsic scatter is unused.
    """
    log_w, x_m, x_s = latent_x
    mean = intercept + slope * x_m
    # The sign of the slope does not matter because each component is symmetric.
    std = np.maximum(np.abs(slope) * x_s, 1e-300)
    lower, upper = np.full(mean.shape, -9.0), np.full(mean.shape, 9.0)
    if y_likelihood.positive_rate_required:
        with np.errstate(over='ignore'):
            lower = np.clip(-mean / std, -9.0, 9.0)

    def log_f(z):
        rate = mean[..., None] + std[..., None] * z
        valid = np.isfinite(rate)
        if y_likelihood.positive_rate_required:
            valid &= rate > 0
        log_prob = y_likelihood.log_likelihood(y_obs[:, None, None],
                                               np.where(valid, rate, 1.0))
        return np.where(valid, log_prob - 0.5 * z ** 2 - 0.5 * np.log(2.0 * np.pi), -np.inf)

    log_prob = _log_integral(log_f, lower, upper, passes=2)
    return float(np.sum(logsumexp(log_w + log_prob, axis=1)))


def _initialize_count_line(size, x, y, y_likelihood, prior_intercept, prior_slope, rng):
    """Draw lines with a nearly constant positive rate over the observed X range."""
    rate = y_likelihood.initial_rate(y)
    offset = x - np.mean(x)
    reach = np.max(np.abs(offset))
    slope = _draw_in_bounds(0.0, 0.2 * rate / reach if reach > 0 else 0.1,
                            prior_slope, size, rng)
    # Raise the line if the slope prior would make the rate negative.
    lowest = np.min(slope[:, None] * offset, axis=1)
    center = np.maximum(rate * np.exp(0.1 * rng.standard_normal(size)), 0.1 * rate - lowest)
    return center - slope * np.mean(x), slope


# =============================================================================
# Priors
# =============================================================================

def _log_prior_sigma_int(sigma_int, prior_spec):
    """Prior on sigma_int.

    ``prior_spec`` is either ``("uniform", lo, hi)`` (default-compatible with
    a (lo, hi) tuple) or ``("half_cauchy", scale)``.
    """
    if sigma_int < 0:
        return -np.inf
    if isinstance(prior_spec, tuple) and len(prior_spec) >= 1 \
            and prior_spec[0] == "half_cauchy":
        scale = float(prior_spec[1])
        # half-Cauchy(0, scale): p(s) = 2 / (pi*scale*(1 + (s/scale)^2)) for s>=0
        return (np.log(2.0) - np.log(np.pi) - np.log(scale)
                - np.log1p((sigma_int / scale) ** 2))
    # Uniform: either ("uniform", lo, hi) or (lo, hi)
    if isinstance(prior_spec, tuple) and len(prior_spec) >= 1 \
            and prior_spec[0] == "uniform":
        lo, hi = float(prior_spec[1]), float(prior_spec[2])
    else:
        lo, hi = float(prior_spec[0]), float(prior_spec[1])
    if not (lo < sigma_int < hi):
        return -np.inf
    return 0.0


def log_prior(theta, prior_intercept, prior_slope, prior_sigma_int):
    intercept, slope, sigma_int = theta
    if not (prior_intercept[0] < intercept < prior_intercept[1]):
        return -np.inf
    if not (prior_slope[0] < slope < prior_slope[1]):
        return -np.inf
    return _log_prior_sigma_int(sigma_int, prior_sigma_int)


# =============================================================================
# Log-probability driver (called by emcee for each walker)
# =============================================================================

def log_probability(theta, ctx):
    """Single argument is a precomputed context dict, avoids per-call kwargs."""
    lp = log_prior(theta[:3],
                   ctx['prior_intercept'],
                   ctx['prior_slope'],
                   ctx['prior_sigma_int'])
    if not np.isfinite(lp):
        return -np.inf

    intercept, slope, sigma_int = theta[:3]
    x_hyper = None
    if ctx['x_prior_bounds'] is not None:
        x_hyper = theta[3:]
        if not np.isfinite(_log_prior_x_hyper(x_hyper, ctx['x_prior_bounds'])):
            return -np.inf

    ll = 0.0
    if ctx['y_likelihood'] is not None:
        latent_x = ctx['latent_x_flat']
        if x_hyper is not None:
            latent_x = _latent_x_given_obs(
                ctx['x_obs'], ctx['detect_mixtures'], x_hyper)
        ll += _count_log_like(intercept, slope, ctx['y_obs'],
                              ctx['y_likelihood'], latent_x)
    else:
        ll += _detection_log_like(
            intercept, slope, sigma_int,
            ctx['x_obs'], ctx['y_obs'],
            ctx['detect_mixtures'],
            ctx['y_upper_mask'], ctx['y_lower_mask'], x_hyper,
        )
        if x_hyper is None:
            ll += _xlimit_log_like(intercept, slope, sigma_int, ctx['xlim_data'])
        else:
            ll += _xlimit_gaussian_log_like(intercept, slope, sigma_int,
                                            ctx['xlim_data'], x_hyper)

    if not np.isfinite(ll):
        return -np.inf
    return lp + ll


# =============================================================================
# X-limit quadrature setup
# =============================================================================

def _build_xlimit_data(x_obs, y_obs, x_upper_limits, x_lower_limits,
                       y_err_low, y_err_high, error_dist,
                       x_quad_n, x_quad_range,
                       y_upper_limits=None, y_lower_limits=None):
    """Precompute trapezoidal nodes and Y mixtures for X-limit points.

    The integration window is intersected with each limit's allowed region.
    The default window extends beyond the detected X range and includes all
    outlying limits. Y censoring masks are retained for the selected points.
    """
    if not isinstance(x_quad_n, (int, np.integer)) or x_quad_n < 2:
        raise ValueError("x_quad_n must be an integer of at least 2")
    q = int(x_quad_n)
    if x_quad_range is not None:
        bounds = np.asarray(x_quad_range, dtype=np.float64)
        if bounds.shape != (2,) or not np.all(np.isfinite(bounds)) or bounds[0] >= bounds[1]:
            raise ValueError("x_quad_range must contain two finite increasing bounds")

    x_ul = (x_upper_limits if x_upper_limits is not None
            else np.zeros_like(x_obs, dtype=bool))
    x_ll = (x_lower_limits if x_lower_limits is not None
            else np.zeros_like(x_obs, dtype=bool))
    xlim_mask = x_ul | x_ll
    if not np.any(xlim_mask):
        return None, xlim_mask

    if x_quad_range is None:
        det_x = x_obs[~xlim_mask] if np.any(~xlim_mask) else x_obs
        x_lo, x_hi = float(np.min(det_x)), float(np.max(det_x))
        span = x_hi - x_lo
        if span == 0:
            span = 1.0
        x_lo -= span
        x_hi += span
        if np.min(x_obs[xlim_mask]) <= x_lo:
            x_lo = float(np.min(x_obs[xlim_mask])) - span
        if np.max(x_obs[xlim_mask]) >= x_hi:
            x_hi = float(np.max(x_obs[xlim_mask])) + span
    else:
        x_lo, x_hi = bounds

    idx_xlim = np.where(xlim_mask)[0]
    x_nodes = np.empty((len(idx_xlim), q))
    log_w_quad = np.empty_like(x_nodes)
    for ii, i in enumerate(idx_xlim):
        if x_ul[i]:
            a, b = x_lo, min(x_obs[i], x_hi)
        else:
            a, b = max(x_obs[i], x_lo), x_hi
        if b <= a:
            raise ValueError(f"X limit at index {i} has no interval within x_quad_range")
        nodes = np.linspace(a, b, q)
        weights = np.full(q, (b - a) / (q - 1))
        weights[[0, -1]] *= 0.5
        x_nodes[ii] = nodes
        log_w_quad[ii] = np.log(weights)

    y_w, y_m, y_s = error_dist.mixture_approx(y_err_low[xlim_mask],
                                              y_err_high[xlim_mask])
    return {
        'n_xlim': len(idx_xlim),
        'x_nodes': x_nodes,
        'log_w_quad': log_w_quad,
        'y_log_weights': _log_weights(y_w),
        'y_means': y_m,
        'y_stds': y_s,
        'y_obs': y_obs[xlim_mask],
        'y_upper_mask': None if y_upper_limits is None else y_upper_limits[xlim_mask],
        'y_lower_mask': None if y_lower_limits is None else y_lower_limits[xlim_mask],
        'idx': idx_xlim,
    }, xlim_mask


# =============================================================================
# Main entry point
# =============================================================================

def bayesian_regression(
    x, y,
    x_err_lower, x_err_upper,
    y_err_lower=None, y_err_upper=None,
    x_upper_limits=None, x_lower_limits=None,
    y_upper_limits=None, y_lower_limits=None,
    error_dist=None,
    y_likelihood=None,
    n_walkers=32, n_steps=5000, burn_in=1000, thin=10,
    prior_intercept=(-100, 100),
    prior_slope=(-100, 100),
    prior_sigma_int=(0, 10),
    x_min=None, x_max=None,
    x_quad_n=21,
    x_quad_range=None,
    show_progress=True,
    make_corner=True,
    random_seed=None,
    x_prior="gaussian",
):
    """Bayesian linear regression with asymmetric errors and limits.

    Parameters
    ----------
    x, y : array-like
        Observed data values.
    x_err_lower, x_err_upper : array-like
        Asymmetric X errors (1-sigma below / above). They describe where the
        true value lies relative to the observed one, as in a published
        ``x +upper -lower``: a large upper error means the truth may be higher.
    y_err_lower, y_err_upper : array-like, optional
        Asymmetric Y errors, with the same meaning as the X errors.
        Ignored when ``y_likelihood`` is set.
    x_upper_limits, x_lower_limits : array-like of bool, optional
        Masks for X censoring. ``x`` holds the limit, and the X errors describe
        the measurement error that the point would have at the limit. Use small
        errors for a limit that is an exact bound on the true value.
    y_upper_limits, y_lower_limits : array-like of bool, optional
        Masks for Y censoring (standard censored-likelihood treatment).
    error_dist : AsymmetricError, optional
        Measurement-error family. Default ``SplitNormal()``. See
        ``BALinFit.distributions`` for other choices.
    y_likelihood : CountLikelihood, optional
        If provided, Y is treated as a noisy count / positive-support
        observation with rate ``lambda = intercept + slope * X_true``
        (``y_err_*`` and ``sigma_int`` are ignored). X/Y limits are unsupported.
    prior_sigma_int : tuple
        Either ``(lo, hi)`` for a uniform prior (back-compatible default),
        ``("uniform", lo, hi)``, or ``("half_cauchy", scale)``.
    x_quad_n : int
        Quadrature nodes per X-limit point. Used only with ``x_prior="flat"``.
    x_quad_range : tuple of (float, float), optional
        ``(x_min, x_max)`` integration window for X_true at X-limit points.
        Used only with ``x_prior="flat"``.
        Default derived from detections with a span margin, expanded to include limits.
    x_prior : {"gaussian", "flat"}
        Prior on latent X_true. ``"gaussian"`` fits the mean and width of the
        X distribution along with the line. ``"flat"`` reproduces the earlier
        behaviour, which biases the slope toward zero when X errors matter
        and treats X limits as exact bounds, ignoring their X errors.

    Returns
    -------
    dict
        Posterior summaries, samples, diagnostics, and a corner plot.
        ``samples`` holds intercept, slope and sigma_int. ``x_prior_samples``
        holds the mean and width of the X prior (None for a flat prior).
        ``autocorr_time`` covers every sampled parameter, in that order.
    """
    rng = np.random.default_rng(random_seed)

    if error_dist is None:
        error_dist = SplitNormal()
    if not isinstance(error_dist, AsymmetricError):
        raise TypeError("error_dist must be an AsymmetricError instance")
    if y_likelihood is not None and not isinstance(y_likelihood, CountLikelihood):
        raise TypeError("y_likelihood must be a CountLikelihood instance")

    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    x_err_lower = np.asarray(x_err_lower, dtype=np.float64)
    x_err_upper = np.asarray(x_err_upper, dtype=np.float64)

    if any(arr.ndim != 1 for arr in (x, y, x_err_lower, x_err_upper)):
        raise ValueError("Input arrays must be one-dimensional.")
    if x_prior not in ("gaussian", "flat"):
        raise ValueError('x_prior must be "gaussian" or "flat"')
    n_data = len(x)
    n_dim = 5 if x_prior == "gaussian" else 3

    if y_likelihood is None:
        if y_err_lower is None or y_err_upper is None:
            raise ValueError(
                "y_err_lower and y_err_upper are required when y_likelihood is None"
            )
        y_err_lower = np.asarray(y_err_lower, dtype=np.float64)
        y_err_upper = np.asarray(y_err_upper, dtype=np.float64)
        if any(arr.shape != (n_data,) for arr in (y_err_lower, y_err_upper)):
            raise ValueError("Y error arrays must match the input shape.")
        if not all(len(arr) == n_data for arr in
                   [y, x_err_lower, x_err_upper, y_err_lower, y_err_upper]):
            raise ValueError("All input arrays must have the same length.")
        if np.any(y_err_lower < 0) or np.any(y_err_upper < 0):
            raise ValueError("y errors must be non-negative")
    else:
        if not all(len(arr) == n_data for arr in [y, x_err_lower, x_err_upper]):
            raise ValueError("All input arrays must have the same length.")
        # Provide zero Y errors so precompute / X-limit code paths still work.
        y_err_lower = np.full(n_data, 1e-6)
        y_err_upper = np.full(n_data, 1e-6)

    if n_data < 2:
        raise ValueError(f"Need at least 2 data points, got {n_data}")
    if np.any(x_err_lower < 0) or np.any(x_err_upper < 0):
        raise ValueError("x errors must be non-negative")
    if any(not np.all(np.isfinite(arr)) for arr in
           (x, y, x_err_lower, x_err_upper, y_err_lower, y_err_upper)):
        raise ValueError("Input values and errors must be finite")
    if isinstance(y_likelihood, Poisson) and (np.any(y < 0) or np.any(y != np.floor(y))):
        raise ValueError("Poisson observations must be non-negative integers")
    if isinstance(y_likelihood, Exponential) and np.any(y < 0):
        raise ValueError("Exponential observations must be non-negative")
    _validate_mcmc(n_walkers, n_dim, n_steps, burn_in, thin)

    # Limit masks
    def _to_mask(arr, name):
        if arr is None:
            return None
        a = np.asarray(arr, dtype=bool)
        if a.shape != (n_data,):
            raise ValueError(f"{name} must have shape ({n_data},)")
        return a

    y_upper_mask = _to_mask(y_upper_limits, "y_upper_limits")
    y_lower_mask = _to_mask(y_lower_limits, "y_lower_limits")
    x_upper_mask = _to_mask(x_upper_limits, "x_upper_limits")
    x_lower_mask = _to_mask(x_lower_limits, "x_lower_limits")

    if y_upper_mask is not None and y_lower_mask is not None:
        if np.any(y_upper_mask & y_lower_mask):
            raise ValueError("Points cannot be both upper and lower Y limits.")
    if x_upper_mask is not None and x_lower_mask is not None:
        if np.any(x_upper_mask & x_lower_mask):
            raise ValueError("Points cannot be both upper and lower X limits.")

    # Count likelihoods do not currently support limits.
    if y_likelihood is not None and (
        (x_upper_mask is not None and np.any(x_upper_mask))
        or (x_lower_mask is not None and np.any(x_lower_mask))
        or (y_upper_mask is not None and np.any(y_upper_mask))
        or (y_lower_mask is not None and np.any(y_lower_mask))
    ):
        raise ValueError("X/Y limits are not supported with count y_likelihood")

    # Floor minimum errors
    x_err_lower = np.maximum(x_err_lower, 1e-6)
    x_err_upper = np.maximum(x_err_upper, 1e-6)
    y_err_lower = np.maximum(y_err_lower, 1e-6)
    y_err_upper = np.maximum(y_err_upper, 1e-6)

    # Error bars locate the truth relative to the observation. The likelihood
    # needs the noise (observed - true), which is the mirror image.
    x_noise_low, x_noise_high = x_err_upper, x_err_lower
    y_noise_low, y_noise_high = y_err_upper, y_err_lower

    # Build X-limit data + xlim_mask
    if x_prior == "flat":
        xlim_data, xlim_mask = _build_xlimit_data(
            x, y, x_upper_mask, x_lower_mask,
            y_noise_low, y_noise_high, error_dist,
            x_quad_n, x_quad_range,
            y_upper_limits=y_upper_mask, y_lower_limits=y_lower_mask,
        )
    else:
        if x_quad_range is not None:
            warnings.warn('x_quad_range is used only with x_prior="flat"', RuntimeWarning)
        xlim_mask = np.zeros(n_data, dtype=bool)
        for mask in (x_upper_mask, x_lower_mask):
            if mask is not None:
                xlim_mask |= mask
        xlim_data = None
        if np.any(xlim_mask):
            xlim_data = {
                'n_xlim': int(np.sum(xlim_mask)),
                'x_obs': x[xlim_mask],
                'y_obs': y[xlim_mask],
                'x_upper': (np.zeros(n_data, dtype=bool) if x_upper_mask is None
                            else x_upper_mask)[xlim_mask],
                'y_upper': None if y_upper_mask is None else y_upper_mask[xlim_mask],
                'y_lower': None if y_lower_mask is None else y_lower_mask[xlim_mask],
                'mixtures': precompute_mixtures(
                    x_noise_low[xlim_mask], x_noise_high[xlim_mask],
                    y_noise_low[xlim_mask], y_noise_high[xlim_mask],
                    error_dist=error_dist),
            }
    detect_mask = ~xlim_mask

    if show_progress:
        n_xlim = 0 if xlim_data is None else xlim_data['n_xlim']
        print(f"Data points: {n_data}  (detections={int(np.sum(detect_mask))}, "
              f"X-limits={n_xlim})")
        print(f"Error family: {error_dist.name}"
              f"  Y likelihood: {y_likelihood.name if y_likelihood else 'gaussian (via error_dist)'}")

    # Precompute mixtures for detection points only
    detect_mixtures = precompute_mixtures(
        x_noise_low[detect_mask], x_noise_high[detect_mask],
        y_noise_low[detect_mask], y_noise_high[detect_mask],
        error_dist=error_dist,
    )

    x_prior_bounds = _x_prior_bounds(x, x_err_lower, x_err_upper) if x_prior == "gaussian" else None

    # Build context for log_probability
    y_upper_det = None if y_upper_mask is None else y_upper_mask[detect_mask]
    y_lower_det = None if y_lower_mask is None else y_lower_mask[detect_mask]

    ctx = {
        'x_obs': x[detect_mask],
        'y_obs': y[detect_mask],
        'detect_mixtures': detect_mixtures,
        'x_prior_bounds': x_prior_bounds,
        'latent_x_flat': (None if y_likelihood is None else
                          _latent_x_given_obs(x[detect_mask], detect_mixtures)),
        'y_upper_mask': y_upper_det,
        'y_lower_mask': y_lower_det,
        'y_likelihood': y_likelihood,
        'xlim_data': xlim_data,
        'prior_intercept': prior_intercept,
        'prior_slope': prior_slope,
        'prior_sigma_int': prior_sigma_int,
    }

    if show_progress:
        print("Starting MCMC...")

    if isinstance(prior_sigma_int, tuple) and prior_sigma_int and prior_sigma_int[0] == "half_cauchy":
        if len(prior_sigma_int) != 2 or not np.isfinite(prior_sigma_int[1]) or prior_sigma_int[1] <= 0:
            raise ValueError("Half-Cauchy scale must be finite and positive")
        sigma_bounds = (0, np.inf)
    else:
        if isinstance(prior_sigma_int, tuple) and prior_sigma_int and prior_sigma_int[0] == "uniform":
            prior_sigma_int = prior_sigma_int[1:]
        sigma_bounds = _prior_bounds(prior_sigma_int, positive=True)

    def redraw(size):
        pos = _initialize_globals(size, x[detect_mask], y[detect_mask],
                                  prior_intercept, prior_slope, sigma_bounds, rng)
        if x_prior_bounds is None:
            return pos
        return np.hstack([pos, _initialize_x_prior(
            size, x, x_err_lower, x_err_upper, x_prior_bounds, rng, detect_mask)])

    def redraw_invalid(size):
        # A straight-line fit to counts can give negative rates.
        pos = redraw(size)
        if y_likelihood is not None and y_likelihood.positive_rate_required:
            pos[:, 0], pos[:, 1] = _initialize_count_line(
                size, x, y, y_likelihood, prior_intercept, prior_slope, rng)
        return pos

    pos = redraw(n_walkers)
    sampler = emcee.EnsembleSampler(
        n_walkers, n_dim, log_probability, args=(ctx,)
    )
    sampler.random_state = np.random.RandomState(rng.integers(0, 2**32, dtype=np.uint32)).get_state()
    pos = _prepare_walkers(sampler, pos, redraw_invalid)
    sampler.run_mcmc(pos, n_steps, progress=show_progress)
    acc_frac = float(np.mean(sampler.acceptance_fraction))
    if not np.isfinite(acc_frac) or acc_frac <= 0:
        raise RuntimeError("MCMC chain has zero or invalid acceptance fraction")

    try:
        tau = sampler.get_autocorr_time(quiet=True)
        converged = bool(np.all(n_steps > 50 * tau))
    except emcee.autocorr.AutocorrError:
        tau = None
        converged = None


    samples = sampler.get_chain(discard=burn_in, thin=thin, flat=True)
    x_prior_samples = samples[:, 3:] if x_prior_bounds is not None else None
    samples = samples[:, :3]

    intercept_samples = samples[:, 0]
    slope_samples = samples[:, 1]
    sigma_int_samples = samples[:, 2]

    intercept_median = float(np.median(intercept_samples))
    intercept_p16 = float(np.percentile(intercept_samples, 16))
    intercept_p84 = float(np.percentile(intercept_samples, 84))

    slope_median = float(np.median(slope_samples))
    slope_p16 = float(np.percentile(slope_samples, 16))
    slope_p84 = float(np.percentile(slope_samples, 84))

    sigma_int_median = float(np.median(sigma_int_samples))
    sigma_int_p16 = float(np.percentile(sigma_int_samples, 16))
    sigma_int_p84 = float(np.percentile(sigma_int_samples, 84))

    if make_corner:
        import corner

        figure = corner.corner(
            samples,
            labels=["Intercept", "Slope", r"$\sigma_{\mathrm{int}}$"],
            truths=[intercept_median, slope_median, sigma_int_median],
            quantiles=[0.16, 0.5, 0.84],
            show_titles=True,
            title_kwargs={"fontsize": 12},
        )
    else:
        figure = None

    x_plot_min = x_min if x_min is not None else float(np.min(x))
    x_plot_max = x_max if x_max is not None else float(np.max(x))
    x_plot = np.linspace(x_plot_min, x_plot_max, 100)
    y_predictions = samples[:, 0:1] + samples[:, 1:2] * x_plot
    y_median_plot = np.percentile(y_predictions, 50, axis=0)
    y_lower_plot = np.percentile(y_predictions, 16, axis=0)
    y_upper_plot = np.percentile(y_predictions, 84, axis=0)

    return {
        'intercept_median': intercept_median,
        'intercept_err_lower': intercept_median - intercept_p16,
        'intercept_err_upper': intercept_p84 - intercept_median,
        'slope_median': slope_median,
        'slope_err_lower': slope_median - slope_p16,
        'slope_err_upper': slope_p84 - slope_median,
        'sigma_int_median': sigma_int_median,
        'sigma_int_err_lower': sigma_int_median - sigma_int_p16,
        'sigma_int_err_upper': sigma_int_p84 - sigma_int_median,
        'x_plot': x_plot,
        'y_median': y_median_plot,
        'y_lower': y_lower_plot,
        'y_upper': y_upper_plot,
        'corner_figure': figure,
        'samples': samples,
        'x_prior': x_prior,
        'x_prior_samples': x_prior_samples,
        'autocorr_time': tau,
        'acceptance_fraction': acc_frac,
        'converged': converged,
        'n_data': n_data,
        'n_dim': n_dim,
        'n_walkers': n_walkers,
        'n_steps': n_steps,
        'burn_in': burn_in,
        'thin': thin,
        'error_dist_name': error_dist.name,
        'y_likelihood_name': y_likelihood.name if y_likelihood else None,
    }


# =============================================================================
# Back-compat: standalone split-normal helpers (delegate to distributions.SplitNormal)
# =============================================================================

_SPLIT_NORMAL_SINGLETON = SplitNormal()


def split_normal_logpdf(x, mu, sigma_low, sigma_high):
    return _SPLIT_NORMAL_SINGLETON.log_pdf(x, mu, sigma_low, sigma_high)


def split_normal_logcdf(x, mu, sigma_low, sigma_high):
    return _SPLIT_NORMAL_SINGLETON.log_cdf(x, mu, sigma_low, sigma_high)


def split_normal_logsf(x, mu, sigma_low, sigma_high):
    return _SPLIT_NORMAL_SINGLETON.log_sf(x, mu, sigma_low, sigma_high)
