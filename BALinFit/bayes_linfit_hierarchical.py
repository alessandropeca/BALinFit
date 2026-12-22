"""
BALinFit: Hierarchical Bayesian Linear Regression

This module implements a hierarchical Bayesian model for linear regression
with asymmetric errors in both X and Y, plus support for upper/lower limits.

The approach uses latent X_true variables and a split-normal likelihood
to properly handle asymmetric measurement uncertainties. By default the latent
values share a Gaussian prior whose mean and width are fitted with the line.
"""

from scipy.special import log_ndtr, ndtr, owens_t
from scipy.stats import norm
import emcee
import numpy as np
import warnings


# =============================================================================
# SPLIT-NORMAL DISTRIBUTION FUNCTIONS
# =============================================================================

def split_normal_logpdf(x, mu, sigma_low, sigma_high):
    """
    Log-probability density of split-normal (two-piece normal) distribution.

    The split-normal distribution has different standard deviations for
    values below (sigma_low) and above (sigma_high) the mode.

    Parameters
    ----------
    x : float or ndarray
        Value(s) to evaluate.
    mu : float or ndarray
        Location parameter (mode of the distribution).
    sigma_low : float or ndarray
        Scale parameter for x < mu.
    sigma_high : float or ndarray
        Scale parameter for x >= mu.

    Returns
    -------
    float or ndarray
        Log-probability density value(s).

    Notes
    -----
    The PDF is defined as:
        f(x) = A * exp(-(x-mu)^2 / (2*sigma_low^2))   if x < mu
        f(x) = A * exp(-(x-mu)^2 / (2*sigma_high^2))  if x >= mu

    where A = sqrt(2/pi) / (sigma_low + sigma_high) is the normalization.
    """
    x = np.asarray(x, dtype=np.float64)
    mu = np.asarray(mu, dtype=np.float64)
    sigma_low = np.asarray(sigma_low, dtype=np.float64)
    sigma_high = np.asarray(sigma_high, dtype=np.float64)

    # Normalization constant
    log_A = 0.5 * np.log(2.0 / np.pi) - np.log(sigma_low + sigma_high)

    # Residual from mode
    residual = x - mu

    # Select sigma based on which side of the mode we're on
    sigma = np.where(residual < 0, sigma_low, sigma_high)

    # Log-PDF
    return log_A - 0.5 * (residual / sigma) ** 2


def split_normal_logcdf(x, mu, sigma_low, sigma_high):
    """
    Log-CDF of split-normal distribution: log P(X < x).

    Parameters
    ----------
    x : float or ndarray
        Value(s) to evaluate.
    mu : float or ndarray
        Location parameter (mode).
    sigma_low : float or ndarray
        Scale for x < mu.
    sigma_high : float or ndarray
        Scale for x >= mu.

    Returns
    -------
    float or ndarray
        Log-CDF value(s).
    """
    x = np.asarray(x, dtype=np.float64)
    mu = np.asarray(mu, dtype=np.float64)
    sigma_low = np.asarray(sigma_low, dtype=np.float64)
    sigma_high = np.asarray(sigma_high, dtype=np.float64)

    # Weight of each half
    w_low = sigma_low / (sigma_low + sigma_high)
    w_high = sigma_high / (sigma_low + sigma_high)

    # Handle scalar vs array
    scalar_input = x.ndim == 0
    if scalar_input:
        x = x.reshape(1)
        mu = mu.reshape(1) if hasattr(mu, 'reshape') else np.array([mu])
        sigma_low = sigma_low.reshape(1) if hasattr(sigma_low, 'reshape') else np.array([sigma_low])
        sigma_high = sigma_high.reshape(1) if hasattr(sigma_high, 'reshape') else np.array([sigma_high])
        w_low = w_low.reshape(1) if hasattr(w_low, 'reshape') else np.array([w_low])
        w_high = w_high.reshape(1) if hasattr(w_high, 'reshape') else np.array([w_high])

    # Standardized values
    z_low = (x - mu) / sigma_low
    z_high = (x - mu) / sigma_high

    result = np.zeros_like(x, dtype=np.float64)

    # For x < mu: CDF = w_low * 2 * Phi(z_low)
    mask_low = x < mu
    if np.any(mask_low):
        result[mask_low] = w_low[mask_low] * 2.0 * norm.cdf(z_low[mask_low])

    # For x >= mu: CDF = w_low + w_high * 2 * (Phi(z_high) - 0.5)
    mask_high = ~mask_low
    if np.any(mask_high):
        result[mask_high] = (w_low[mask_high] +
                             w_high[mask_high] * 2.0 * (norm.cdf(z_high[mask_high]) - 0.5))

    # Clip to avoid log(0)
    result = np.clip(result, 1e-300, 1.0)

    if scalar_input:
        return np.log(result[0])
    return np.log(result)


def split_normal_logsf(x, mu, sigma_low, sigma_high):
    """
    Log-survival function of split-normal: log P(X > x) = log(1 - CDF).

    Parameters
    ----------
    x : float or ndarray
        Value(s) to evaluate.
    mu : float or ndarray
        Location parameter (mode).
    sigma_low : float or ndarray
        Scale for x < mu.
    sigma_high : float or ndarray
        Scale for x >= mu.

    Returns
    -------
    float or ndarray
        Log-survival function value(s).
    """
    x = np.asarray(x, dtype=np.float64)
    mu = np.asarray(mu, dtype=np.float64)
    sigma_low = np.asarray(sigma_low, dtype=np.float64)
    sigma_high = np.asarray(sigma_high, dtype=np.float64)

    w_low = sigma_low / (sigma_low + sigma_high)
    w_high = sigma_high / (sigma_low + sigma_high)

    # Handle scalar vs array
    scalar_input = x.ndim == 0
    if scalar_input:
        x = x.reshape(1)
        mu = mu.reshape(1)
        sigma_low = sigma_low.reshape(1)
        sigma_high = sigma_high.reshape(1)
        w_low = w_low.reshape(1)
        w_high = w_high.reshape(1)

    z_low = (x - mu) / sigma_low
    z_high = (x - mu) / sigma_high

    result = np.zeros_like(x, dtype=np.float64)

    # For x < mu: SF = 1 - w_low * 2 * Phi(z_low)
    mask_low = x < mu
    if np.any(mask_low):
        result[mask_low] = 1.0 - w_low[mask_low] * 2.0 * norm.cdf(z_low[mask_low])

    # For x >= mu: SF = w_high * 2 * Phi(-z_high)
    mask_high = ~mask_low
    if np.any(mask_high):
        result[mask_high] = w_high[mask_high] * 2.0 * norm.sf(z_high[mask_high])

    result = np.clip(result, 1e-300, 1.0)

    if scalar_input:
        return np.log(result[0])
    return np.log(result)


# Sum of split-normal noise and Gaussian intrinsic scatter. Each half of the
# split-normal convolved with a Gaussian is a skew-normal distribution, so the
# density needs only the normal CDF and the CDF needs Owen's T function.

def _convolved_sides(sigma_low, sigma_high, scatter):
    """Yield weight, total sigma and skewness for the two halves."""
    for sigma, sign in ((sigma_low, -1.0), (sigma_high, 1.0)):
        yield sigma / (sigma_low + sigma_high), np.hypot(sigma, scatter), sign * sigma / scatter


def _convolved_logpdf(residual, sigma_low, sigma_high, scatter):
    """Log density of split-normal noise plus N(0, scatter^2)."""
    if scatter <= 0:
        return split_normal_logpdf(residual, 0.0, sigma_low, sigma_high)
    low, high = (
        np.log(2.0 * w) - 0.5 * np.log(2.0 * np.pi) - np.log(total)
        - 0.5 * (residual / total) ** 2 + log_ndtr(skew * residual / total)
        for w, total, skew in _convolved_sides(sigma_low, sigma_high, scatter)
    )
    return np.logaddexp(low, high)


def _convolved_logcdf(residual, sigma_low, sigma_high, scatter):
    """Log CDF of split-normal noise plus N(0, scatter^2)."""
    if scatter <= 0:
        return split_normal_logcdf(residual, np.zeros_like(residual), sigma_low, sigma_high)
    total_prob = 0.0
    for w, total, skew in _convolved_sides(sigma_low, sigma_high, scatter):
        z = residual / total
        total_prob = total_prob + w * np.maximum(ndtr(z) - 2.0 * owens_t(z, skew), 0.0)
    return np.log(np.clip(total_prob, 1e-300, 1.0))


def _convolved_logsf(residual, sigma_low, sigma_high, scatter):
    """Log survival function, by mirroring the CDF."""
    return _convolved_logcdf(-residual, sigma_high, sigma_low, scatter)


# =============================================================================
# LIKELIHOOD FUNCTIONS
# =============================================================================

def log_likelihood_hierarchical(theta, x_obs, y_obs,
                                 x_err_low, x_err_high,
                                 y_err_low, y_err_high,
                                 x_upper_limits, x_lower_limits,
                                 y_upper_limits, y_lower_limits,
                                 use_split_normal_for_limits=False):
    """
    Hierarchical log-likelihood with asymmetric errors and limits.

    This function computes the log-likelihood for a linear model where:
    - X_true values are latent (unknown) parameters
    - Both X and Y have asymmetric measurement errors
    - Some points may be upper or lower limits (censored data)

    Parameters
    ----------
    theta : ndarray
        Parameters: [intercept, slope, sigma_int, X_true_0, X_true_1, ...]
    x_obs, y_obs : ndarray
        Observed data values.
    x_err_low, x_err_high : ndarray
        Asymmetric x errors (lower and upper 1-sigma).
    y_err_low, y_err_high : ndarray
        Asymmetric y errors (lower and upper 1-sigma).
    x_upper_limits, x_lower_limits : ndarray of bool or None
        Boolean masks for x limits.
    y_upper_limits, y_lower_limits : ndarray of bool or None
        Boolean masks for y limits.
    use_split_normal_for_limits : bool, default=False
        If True, use full split-normal CDF for limits (more rigorous).
        If False, use Gaussian CDF with effective sigma (faster, default).

    Returns
    -------
    float
        Log-likelihood value.
    """
    n_data = len(x_obs)

    # Unpack parameters
    intercept = theta[0]
    slope = theta[1]
    sigma_int = theta[2]
    x_true = theta[3:]

    if len(x_true) != n_data:
        return -np.inf

    # Initialize limit masks (default to all False if None)
    x_ul = x_upper_limits if x_upper_limits is not None else np.zeros(n_data, dtype=bool)
    x_ll = x_lower_limits if x_lower_limits is not None else np.zeros(n_data, dtype=bool)
    y_ul = y_upper_limits if y_upper_limits is not None else np.zeros(n_data, dtype=bool)
    y_ll = y_lower_limits if y_lower_limits is not None else np.zeros(n_data, dtype=bool)

    # Detection masks
    x_detected = ~(x_ul | x_ll)
    y_detected = ~(y_ul | y_ll)

    log_like = 0.0

    # Error bars locate the truth relative to the observation, so the noise
    # (observed - true) is their mirror image: each split-normal call below
    # takes the upper error as its low scale and the lower error as its high scale.

    # =========================================================================
    # X MEASUREMENT MODEL: P(X_obs | X_true)
    # =========================================================================

    # X detected points: split-normal likelihood
    if np.any(x_detected):
        log_like += np.sum(split_normal_logpdf(
            x_obs[x_detected],
            x_true[x_detected],
            x_err_high[x_detected],
            x_err_low[x_detected]
        ))

    # X upper limits: P(X_true < X_obs)
    if np.any(x_ul):
        if use_split_normal_for_limits:
            log_like += np.sum(split_normal_logcdf(
                x_obs[x_ul],
                x_true[x_ul],
                x_err_high[x_ul],
                x_err_low[x_ul]
            ))
        else:
            # Simplified: use upper error for upper limits
            sigma_x = np.maximum(x_err_high[x_ul], 1e-6)
            log_like += np.sum(norm.logcdf(x_obs[x_ul], loc=x_true[x_ul], scale=sigma_x))

    # X lower limits: P(X_true > X_obs)
    if np.any(x_ll):
        if use_split_normal_for_limits:
            log_like += np.sum(split_normal_logsf(
                x_obs[x_ll],
                x_true[x_ll],
                x_err_high[x_ll],
                x_err_low[x_ll]
            ))
        else:
            # Simplified: use lower error for lower limits
            sigma_x = np.maximum(x_err_low[x_ll], 1e-6)
            log_like += np.sum(norm.logsf(x_obs[x_ll], loc=x_true[x_ll], scale=sigma_x))

    # =========================================================================
    # Y MEASUREMENT MODEL: P(Y_obs | Y_model)
    # =========================================================================

    # Compute model prediction
    y_model = intercept + slope * x_true

    # Detections and exact limits convolve the split-normal noise with intrinsic
    # scatter. The simplified limits add one error bar and scatter in quadrature.
    y_sigma_low_total = np.sqrt(y_err_low**2 + sigma_int**2)
    y_sigma_high_total = np.sqrt(y_err_high**2 + sigma_int**2)

    # Y detected points: split-normal likelihood
    if np.any(y_detected):
        log_like += np.sum(_convolved_logpdf(
            y_obs[y_detected] - y_model[y_detected],
            y_err_high[y_detected],
            y_err_low[y_detected],
            sigma_int
        ))

    # Y upper limits: P(Y_true < Y_obs)
    if np.any(y_ul):
        if use_split_normal_for_limits:
            log_like += np.sum(_convolved_logcdf(
                y_obs[y_ul] - y_model[y_ul],
                y_err_high[y_ul],
                y_err_low[y_ul],
                sigma_int
            ))
        else:
            # Simplified: use upper error for upper limits
            sigma_y = y_sigma_high_total[y_ul]
            log_like += np.sum(norm.logcdf(y_obs[y_ul], loc=y_model[y_ul], scale=sigma_y))

    # Y lower limits: P(Y_true > Y_obs)
    if np.any(y_ll):
        if use_split_normal_for_limits:
            log_like += np.sum(_convolved_logsf(
                y_obs[y_ll] - y_model[y_ll],
                y_err_high[y_ll],
                y_err_low[y_ll],
                sigma_int
            ))
        else:
            # Simplified: use lower error for lower limits
            sigma_y = y_sigma_low_total[y_ll]
            log_like += np.sum(norm.logsf(y_obs[y_ll], loc=y_model[y_ll], scale=sigma_y))

    return log_like


# =============================================================================
# PRIOR FUNCTIONS
# =============================================================================

def _x_prior_bounds(x, x_err_low, x_err_high):
    """Uniform prior bounds for the mean and width of the Gaussian X prior.

    The bounds are ten times wider than the data, so they matter only when a
    handful of points cannot constrain the X distribution.
    """
    scale = max(float(np.ptp(x)), float(np.max(x_err_low)), float(np.max(x_err_high)))
    return ((float(np.min(x)) - 10.0 * scale, float(np.max(x)) + 10.0 * scale),
            (0.0, 10.0 * scale))


def _initialize_x_prior(n_walkers, x, x_err_low, x_err_high, bounds, rng, detected=None):
    """Start the X prior near the observed mean and error-corrected spread."""
    if detected is None or not np.any(detected):
        detected = np.ones(len(x), dtype=bool)
    x, err = x[detected], 0.5 * (x_err_low + x_err_high)[detected]
    spread = float(np.std(x)) or bounds[1][1] / 10.0
    width = np.sqrt(max(spread ** 2 - np.mean(err ** 2), (0.3 * spread) ** 2))
    return np.column_stack([
        _draw_in_bounds(float(np.mean(x)), 0.1 * width, bounds[0], n_walkers, rng),
        _draw_in_bounds(width, 0.1 * width, bounds[1], n_walkers, rng),
    ])


def _log_prior_x_hyper(x_hyper, bounds):
    """Uniform prior on the mean and width of the X distribution."""
    inside = all(lo < value < hi for value, (lo, hi) in zip(x_hyper, bounds))
    return 0.0 if inside else -np.inf


def log_prior_hierarchical(theta, n_data, x_obs, x_err_low, x_err_high,
                            prior_intercept=(-100, 100),
                            prior_slope=(-100, 100),
                            prior_sigma_int=(0, 10),
                            x_free=None):
    """
    Log-prior for hierarchical model.

    Parameters
    ----------
    theta : ndarray
        Parameters: [intercept, slope, sigma_int, X_true_0, ...]
    n_data : int
        Number of data points.
    x_obs : ndarray
        Observed x values (used for X_true prior).
    x_err_low, x_err_high : ndarray
        X error bars (used for X_true prior width).
    prior_intercept : tuple, default=(-100, 100)
        Uniform prior bounds for intercept.
    prior_slope : tuple, default=(-100, 100)
        Uniform prior bounds for slope.
    prior_sigma_int : tuple, default=(0, 10)
        Uniform prior bounds for intrinsic scatter.
    x_free : ndarray of bool or None
        Points whose X_true may lie at any distance from x_obs. Used for X
        limits, where the true value can be far beyond the limit.

    Returns
    -------
    float
        Log-prior probability.
    """
    intercept = theta[0]
    slope = theta[1]
    sigma_int = theta[2]
    x_true = theta[3:]

    # Uniform prior on intercept
    if not (prior_intercept[0] < intercept < prior_intercept[1]):
        return -np.inf

    # Uniform prior on slope
    if not (prior_slope[0] < slope < prior_slope[1]):
        return -np.inf

    # Uniform prior on sigma_int (must be positive)
    if not (max(0.0, prior_sigma_int[0]) < sigma_int < prior_sigma_int[1]):
        return -np.inf

    # Weakly informative prior on X_true: must be within ~5 sigma of X_obs
    # This prevents X_true from wandering too far from observed values
    sigma_prior = 5.0 * np.maximum(np.maximum(x_err_low, x_err_high), 0.1)
    outside = np.abs(x_true - x_obs) > sigma_prior
    if x_free is not None:
        outside &= ~x_free
    if np.any(outside):
        return -np.inf

    return 0.0


def log_probability_hierarchical(theta, x_obs, y_obs,
                                  x_err_low, x_err_high,
                                  y_err_low, y_err_high,
                                  x_upper_limits, x_lower_limits,
                                  y_upper_limits, y_lower_limits,
                                  use_split_normal_for_limits=False,
                                  prior_intercept=(-100, 100),
                                  prior_slope=(-100, 100),
                                  prior_sigma_int=(0, 10),
                                  x_prior_bounds=None):
    """
    Full log-posterior probability (prior + likelihood).

    Parameters
    ----------
    theta : ndarray
        Parameters: [intercept, slope, sigma_int, X_true_0, ...]
    x_obs, y_obs : ndarray
        Observed data.
    x_err_low, x_err_high, y_err_low, y_err_high : ndarray
        Asymmetric errors.
    x_upper_limits, x_lower_limits : ndarray of bool or None
        X limit flags.
    y_upper_limits, y_lower_limits : ndarray of bool or None
        Y limit flags.
    use_split_normal_for_limits : bool
        Whether to use full split-normal for limits.
    prior_intercept, prior_slope, prior_sigma_int : tuple
        Prior bounds.
    x_prior_bounds : tuple or None
        Bounds on the mean and width of a Gaussian X_true prior, which are then
        the last two entries of theta. None means a flat X_true prior.

    Returns
    -------
    float
        Log-posterior probability.
    """
    n_data = len(x_obs)

    lp_x = 0.0
    x_free = None
    if x_prior_bounds is not None:
        theta, (mu, tau) = theta[:-2], theta[-2:]
        if not np.isfinite(_log_prior_x_hyper((mu, tau), x_prior_bounds)):
            return -np.inf
        lp_x = float(np.sum(norm.logpdf(theta[3:], mu, tau)))
        # The Gaussian prior already keeps limit points finite. With a flat prior
        # they still need the bound around x_obs.
        x_free = np.zeros(n_data, dtype=bool)
        for mask in (x_upper_limits, x_lower_limits):
            if mask is not None:
                x_free |= mask

    # Compute log-prior
    lp = log_prior_hierarchical(
        theta, n_data, x_obs, x_err_low, x_err_high,
        prior_intercept, prior_slope, prior_sigma_int, x_free
    )

    if not np.isfinite(lp):
        return -np.inf

    # Compute log-likelihood
    ll = log_likelihood_hierarchical(
        theta, x_obs, y_obs,
        x_err_low, x_err_high,
        y_err_low, y_err_high,
        x_upper_limits, x_lower_limits,
        y_upper_limits, y_lower_limits,
        use_split_normal_for_limits
    )

    if not np.isfinite(ll):
        return -np.inf

    return lp + lp_x + ll


# =============================================================================
# WALKER INITIALIZATION
# =============================================================================

def _prior_bounds(bounds, positive=False):
    """Validate an open interval used to initialize walkers."""
    try:
        lo, hi = map(float, bounds)
    except (TypeError, ValueError):
        raise ValueError("Prior bounds must contain two numbers") from None
    if np.isnan(lo) or np.isnan(hi):
        raise ValueError("Prior bounds must not be NaN")
    if positive:
        lo = max(0.0, lo)
    if not lo < hi:
        raise ValueError("Prior bounds must be ordered and nonempty")
    if not np.nextafter(lo, hi) < hi:
        raise ValueError("Prior bounds have no representable interior")
    return lo, hi


def _draw_in_bounds(center, scale, bounds, size, rng):
    """Draw a small, variable cloud strictly within an open interval."""
    lo, hi = _prior_bounds(bounds)
    if not np.isfinite(center):
        center = 0.0
    if not np.isfinite(scale) or scale <= 0:
        scale = 0.1
    if np.isfinite(lo) and np.isfinite(hi):
        width = hi - lo
        if np.isfinite(width):
            scale = min(scale, width * 0.05)
    scale = max(scale, abs(np.spacing(center)) * 4)
    lower = max(np.nextafter(lo, hi), lo + scale)
    upper = min(np.nextafter(hi, lo), hi - scale)
    if lower > upper:
        lower, upper = np.nextafter(lo, hi), np.nextafter(hi, lo)
    center = np.clip(center, lower, upper)
    draws = rng.normal(center, scale, size)
    invalid = ~np.isfinite(draws) | (draws <= lo) | (draws >= hi)
    for _ in range(100):
        if not np.any(invalid):
            return draws
        draws[invalid] = rng.normal(center, scale, np.sum(invalid))
        invalid = ~np.isfinite(draws) | (draws <= lo) | (draws >= hi)
    raise ValueError("Could not draw walkers inside the prior bounds")


def _initialize_globals(n_walkers, x, y, prior_intercept, prior_slope,
                        sigma_bounds, rng):
    """Initialize the three global parameters using a simple linear fit."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) >= 2:
        dx = x - np.mean(x)
        denom = np.dot(dx, dx)
        slope = np.dot(dx, y - np.mean(y)) / denom if denom > 0 else 0.0
        intercept = np.mean(y) - slope * np.mean(x)
    else:
        intercept, slope = (float(y[0]) if len(y) else 0.0), 0.0
    scatter = max(float(np.std(y - (intercept + slope * x))), 0.1) if len(x) else 0.1
    pos = np.empty((n_walkers, 3))
    pos[:, 0] = _draw_in_bounds(intercept, 0.1, prior_intercept, n_walkers, rng)
    pos[:, 1] = _draw_in_bounds(slope, 0.05, prior_slope, n_walkers, rng)
    pos[:, 2] = _draw_in_bounds(scatter, 0.1 * scatter, sigma_bounds, n_walkers, rng)
    return pos


def _prepare_walkers(sampler, pos, redraw):
    """Replace nonfinite initial positions, with a bounded number of attempts."""
    log_prob, _ = sampler.compute_log_prob(pos)
    invalid = ~np.isfinite(log_prob)
    for _ in range(100):
        if not np.any(invalid):
            return pos
        pos[invalid] = redraw(int(np.sum(invalid)))
        log_prob, _ = sampler.compute_log_prob(pos[invalid])
        invalid[invalid.copy()] = ~np.isfinite(log_prob)
    if np.any(invalid):
        raise ValueError("Could not initialize walkers with finite log probability")
    return pos


def _validate_mcmc(n_walkers, n_dim, n_steps, burn_in, thin):
    for name, value in (("n_walkers", n_walkers), ("n_steps", n_steps),
                        ("burn_in", burn_in), ("thin", thin)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
            raise ValueError(f"{name} must be an integer")
    if n_walkers < 2 * n_dim:
        raise ValueError(f"n_walkers must be at least 2*n_dim ({2*n_dim})")
    if burn_in < 0 or burn_in >= n_steps:
        raise ValueError("burn_in must be nonnegative and less than n_steps")
    if thin < 1 or n_steps - burn_in < thin:
        raise ValueError("thin must be positive and no greater than n_steps - burn_in")


def initialize_walkers(n_walkers, x_obs, y_obs, x_err_low, x_err_high,
                       prior_intercept=(-100, 100), prior_slope=(-100, 100),
                       prior_sigma_int=(0, 10), rng=None):
    """Initialize global parameters and latent X values within their priors."""
    if rng is None:
        rng = np.random.default_rng()
    sigma_bounds = _prior_bounds(prior_sigma_int, positive=True)
    pos = np.empty((n_walkers, 3 + len(x_obs)))
    pos[:, :3] = _initialize_globals(n_walkers, x_obs, y_obs, prior_intercept,
                                    prior_slope, sigma_bounds, rng)
    sigma_x = np.maximum((np.asarray(x_err_low) + np.asarray(x_err_high)) / 2, 0.01)
    pos[:, 3:] = np.asarray(x_obs) + 0.1 * sigma_x * rng.standard_normal((n_walkers, len(x_obs)))
    limit = 5 * np.maximum(np.maximum(x_err_low, x_err_high), 0.1)
    pos[:, 3:] = np.clip(pos[:, 3:], np.asarray(x_obs) - limit, np.asarray(x_obs) + limit)
    return pos


# =============================================================================
# INPUT VALIDATION
# =============================================================================

def validate_inputs(x, y, x_err_lower, x_err_upper, y_err_lower, y_err_upper,
                    x_upper_limits, x_lower_limits, y_upper_limits, y_lower_limits,
                    n_walkers, n_steps, burn_in, thin, n_x_prior=0):
    """
    Validate all inputs and convert to appropriate types.

    Returns
    -------
    tuple
        Validated and converted arrays.

    Raises
    ------
    ValueError
        If inputs are invalid.
    """
    # Convert to numpy arrays
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    x_err_lower = np.asarray(x_err_lower, dtype=np.float64)
    x_err_upper = np.asarray(x_err_upper, dtype=np.float64)
    y_err_lower = np.asarray(y_err_lower, dtype=np.float64)
    y_err_upper = np.asarray(y_err_upper, dtype=np.float64)

    arrays = (x, y, x_err_lower, x_err_upper, y_err_lower, y_err_upper)
    if any(arr.ndim != 1 for arr in arrays):
        raise ValueError("All input arrays must be one-dimensional")
    n_data = len(x)
    if any(len(arr) != n_data for arr in arrays):
        raise ValueError("All input arrays must have the same length.")
    if n_data < 2:
        raise ValueError(f"Need at least 2 data points, got {n_data}")
    if any(not np.all(np.isfinite(arr)) for arr in arrays):
        raise ValueError("Data and errors must be finite")
    if np.any(x_err_lower < 0) or np.any(x_err_upper < 0):
        raise ValueError("x errors must be non-negative")
    if np.any(y_err_lower < 0) or np.any(y_err_upper < 0):
        raise ValueError("y errors must be non-negative")

    def to_mask(arr, name):
        if arr is None:
            return None
        arr = np.asarray(arr, dtype=bool)
        if arr.shape != (n_data,):
            raise ValueError(f"{name} must have shape ({n_data},)")
        return arr

    x_upper_limits = to_mask(x_upper_limits, "x_upper_limits")
    x_lower_limits = to_mask(x_lower_limits, "x_lower_limits")
    y_upper_limits = to_mask(y_upper_limits, "y_upper_limits")
    y_lower_limits = to_mask(y_lower_limits, "y_lower_limits")

    # Check for conflicting limits (point cannot be both upper and lower limit)
    if x_upper_limits is not None and x_lower_limits is not None:
        conflicting_x = x_upper_limits & x_lower_limits
        if np.any(conflicting_x):
            raise ValueError(
                f"Points cannot be both upper and lower limits. "
                f"Conflicting x indices: {np.where(conflicting_x)[0].tolist()}"
            )
    if y_upper_limits is not None and y_lower_limits is not None:
        conflicting_y = y_upper_limits & y_lower_limits
        if np.any(conflicting_y):
            raise ValueError(
                f"Points cannot be both upper and lower limits. "
                f"Conflicting y indices: {np.where(conflicting_y)[0].tolist()}"
            )

    # Warn if all points are limits (no detections)
    n_y_limits = 0
    if y_upper_limits is not None:
        n_y_limits += np.sum(y_upper_limits)
    if y_lower_limits is not None:
        n_y_limits += np.sum(y_lower_limits)
    if n_y_limits == n_data:
        warnings.warn(
            "All Y values are limits (no detections). "
            "Results may be poorly constrained.",
            RuntimeWarning
        )

    # Validate MCMC parameters
    n_dim = 3 + n_data + n_x_prior
    _validate_mcmc(n_walkers, n_dim, n_steps, burn_in, thin)

    return (x, y, x_err_lower, x_err_upper, y_err_lower, y_err_upper,
            x_upper_limits, x_lower_limits, y_upper_limits, y_lower_limits)


# =============================================================================
# MAIN FUNCTION
# =============================================================================

def bayesian_regression(x, y, x_err_lower, x_err_upper,
                                      y_err_lower, y_err_upper,
                                      x_upper_limits=None, x_lower_limits=None,
                                      y_upper_limits=None, y_lower_limits=None,
                                      n_walkers=None, n_steps=5000,
                                      burn_in=2000, thin=10,
                                      use_split_normal_for_limits=False,
                                      prior_intercept=(-100, 100),
                                      prior_slope=(-100, 100),
                                      prior_sigma_int=(0, 10),
                                      x_min=None, x_max=None,
                                      show_progress=True,
                                      random_seed=None,
                                      make_corner=True,
                                      x_prior="gaussian"):
    """
    Hierarchical Bayesian linear regression with asymmetric errors.

    Performs MCMC fitting of a linear model Y = intercept + slope * X
    using latent X_true variables to properly handle measurement errors
    in both X and Y directions.

    Parameters
    ----------
    x : array-like
        Observed x values (independent variable).
    y : array-like
        Observed y values (dependent variable).
    x_err_lower : array-like
        Lower 1-sigma uncertainties in x. Errors describe where the true value
        lies relative to the observed one, as in a published
        ``x +upper -lower``: a large upper error means the truth may be higher.
    x_err_upper : array-like
        Upper 1-sigma uncertainties in x.
    y_err_lower : array-like
        Lower 1-sigma uncertainties in y, with the same meaning.
    y_err_upper : array-like
        Upper 1-sigma uncertainties in y.
    x_upper_limits : array-like of bool, optional
        Boolean mask where True indicates x is an upper limit.
    x_lower_limits : array-like of bool, optional
        Boolean mask where True indicates x is a lower limit.
    y_upper_limits : array-like of bool, optional
        Boolean mask where True indicates y is an upper limit.
    y_lower_limits : array-like of bool, optional
        Boolean mask where True indicates y is a lower limit.
    n_walkers : int, optional
        Number of MCMC walkers. Default: max(4 * n_dim, 50).
    n_steps : int, default=5000
        Number of MCMC steps per walker.
    burn_in : int, default=2000
        Number of initial steps to discard as burn-in.
    thin : int, default=10
        Thinning factor for the chain.
    use_split_normal_for_limits : bool, default=False
        If True, use the full split-normal CDF for limit handling
        (more rigorous but slower). If False, use Gaussian CDF with
        effective sigma (faster, recommended for most cases).
    prior_intercept : tuple, default=(-100, 100)
        Uniform prior bounds for intercept.
    prior_slope : tuple, default=(-100, 100)
        Uniform prior bounds for slope.
    prior_sigma_int : tuple, default=(0, 10)
        Uniform prior bounds for intrinsic scatter.
    x_min : float, optional
        Minimum x for output prediction band. Default: min(x).
    x_max : float, optional
        Maximum x for output prediction band. Default: max(x).
    show_progress : bool, default=True
        Whether to show progress bar during MCMC.
    random_seed : int, optional
        Random seed for reproducibility.
    make_corner : bool, default=True
        Whether to create a corner plot.
    x_prior : {"gaussian", "flat"}
        Prior on latent X_true. ``"gaussian"`` fits the mean and width of the
        X distribution along with the line and adds two parameters. ``"flat"``
        reproduces the earlier behaviour, which biases the slope toward zero
        and keeps X_true within five error bars of ``x``, even for X limits.

    Returns
    -------
    dict
        Dictionary containing:

        - intercept_median : float
            Posterior median of intercept.
        - intercept_err_lower : float
            Lower uncertainty (median - 16th percentile).
        - intercept_err_upper : float
            Upper uncertainty (84th percentile - median).
        - slope_median : float
            Posterior median of slope.
        - slope_err_lower : float
            Lower uncertainty on slope.
        - slope_err_upper : float
            Upper uncertainty on slope.
        - sigma_int_median : float
            Posterior median of intrinsic scatter.
        - sigma_int_err_lower : float
            Lower uncertainty on intrinsic scatter.
        - sigma_int_err_upper : float
            Upper uncertainty on intrinsic scatter.
        - x_plot : ndarray
            X values for plotting prediction band (100 points).
        - y_median : ndarray
            Median prediction at each x_plot point.
        - y_lower : ndarray
            16th percentile prediction (lower 1-sigma band).
        - y_upper : ndarray
            84th percentile prediction (upper 1-sigma band).
        - corner_figure : matplotlib.figure.Figure
            Corner plot of global parameters posterior.
        - samples : ndarray
            Posterior samples of the global parameters and latent X values,
            shape (n_samples, 3 + n_data).
        - x_prior_samples : ndarray or None
            Samples of the mean and width of the X prior.
        - autocorr_time : ndarray or None
            Autocorrelation times for each parameter.
        - acceptance_fraction : float
            Mean acceptance fraction across walkers.
        - converged : bool
            Whether chain appears converged (n_steps > 50 * tau).
    """
    rng = np.random.default_rng(random_seed)

    if x_prior not in ("gaussian", "flat"):
        raise ValueError('x_prior must be "gaussian" or "flat"')
    n_x_prior = 2 if x_prior == "gaussian" else 0
    n_data = np.asarray(x).size
    n_dim = 3 + n_data + n_x_prior

    # Set default number of walkers before validation
    if n_walkers is None:
        n_walkers = max(4 * n_dim, 50)

    # Validate inputs
    (x, y, x_err_lower, x_err_upper, y_err_lower, y_err_upper,
     x_upper_limits, x_lower_limits, y_upper_limits, y_lower_limits) = \
        validate_inputs(x, y, x_err_lower, x_err_upper, y_err_lower, y_err_upper,
                        x_upper_limits, x_lower_limits, y_upper_limits, y_lower_limits,
                        n_walkers, n_steps, burn_in, thin, n_x_prior)

    # Ensure minimum errors (avoid division by zero in split-normal)
    x_err_lower = np.maximum(x_err_lower, 1e-6)
    x_err_upper = np.maximum(x_err_upper, 1e-6)
    y_err_lower = np.maximum(y_err_lower, 1e-6)
    y_err_upper = np.maximum(y_err_upper, 1e-6)

    if show_progress:
        print(f"Model: {n_dim} parameters "
              f"(3 global + {n_data} latent X values + {n_x_prior} X prior)")
        print(f"Using {n_walkers} walkers, {n_steps} steps")
        if use_split_normal_for_limits:
            print("Using full split-normal CDF for limits")
        else:
            print("Using simplified Gaussian CDF for limits (default)")

    # Initialize walkers
    x_prior_bounds = _x_prior_bounds(x, x_err_lower, x_err_upper) if n_x_prior else None
    x_detected = np.ones(n_data, dtype=bool)
    for mask in (x_upper_limits, x_lower_limits):
        if mask is not None:
            x_detected &= ~mask

    def redraw(size):
        pos = initialize_walkers(size, x, y, x_err_lower, x_err_upper,
                                 prior_intercept, prior_slope, prior_sigma_int, rng=rng)
        if x_prior_bounds is None:
            return pos
        hyper = _initialize_x_prior(
            size, x, x_err_lower, x_err_upper, x_prior_bounds, rng, x_detected)
        # Spread limit points over the allowed side, on the scale of the X distribution.
        for mask, sign in ((x_upper_limits, -1.0), (x_lower_limits, 1.0)):
            if mask is not None and np.any(mask):
                step = np.abs(rng.standard_normal((size, int(np.sum(mask)))))
                pos[:, 3:][:, mask] = x[mask] + sign * 0.5 * hyper[:, 1:] * step
        return np.hstack([pos, hyper])

    pos = redraw(n_walkers)

    # Setup sampler
    sampler = emcee.EnsembleSampler(
        n_walkers, n_dim, log_probability_hierarchical,
        args=(x, y, x_err_lower, x_err_upper, y_err_lower, y_err_upper,
              x_upper_limits, x_lower_limits, y_upper_limits, y_lower_limits,
              use_split_normal_for_limits, prior_intercept, prior_slope, prior_sigma_int,
              x_prior_bounds)
    )

    sampler.random_state = np.random.RandomState(rng.integers(0, 2**32, dtype=np.uint32)).get_state()
    pos = _prepare_walkers(sampler, pos, redraw)
    sampler.run_mcmc(pos, n_steps, progress=show_progress)
    acc_frac = float(np.mean(sampler.acceptance_fraction))
    if not np.isfinite(acc_frac) or acc_frac <= 0:
        raise RuntimeError("MCMC chain has zero or invalid acceptance fraction")

    # Check convergence
    converged = True
    try:
        tau = sampler.get_autocorr_time(quiet=True)
        if show_progress:
            print(f"Autocorrelation time (line params): {tau[:3]}, "
                  f"longest of all params: {np.max(tau):.0f}")
        # Latent X values and the X prior must converge too. A NaN time also fails.
        if not np.all(n_steps > 50 * tau):
            converged = False
            longest = np.max(tau)
            advice = (f"Consider increasing n_steps to at least {int(np.ceil(50 * longest))}."
                      if np.isfinite(longest) else
                      "The autocorrelation time of some parameters is undefined.")
            warnings.warn(f"MCMC may not be converged. {advice}", RuntimeWarning)
    except emcee.autocorr.AutocorrError:
        tau = None
        converged = None
        if show_progress:
            print("Could not compute autocorrelation time (chain may be too short)")

    # Check acceptance fraction
    if show_progress:
        print(f"Mean acceptance fraction: {acc_frac:.3f}")
    if acc_frac < 0.1 or acc_frac > 0.7:
        warnings.warn(
            f"Acceptance fraction {acc_frac:.3f} is outside typical range [0.1, 0.7]. "
            f"Consider adjusting walker initialization or prior bounds.",
            RuntimeWarning
        )

    # Extract samples
    samples = sampler.get_chain(discard=burn_in, thin=thin, flat=True)
    x_prior_samples = samples[:, 3 + n_data:] if n_x_prior else None
    samples = samples[:, :3 + n_data]

    if show_progress:
        print(f"Extracted {len(samples)} posterior samples")

    # Compute statistics for global parameters
    intercept_samples = samples[:, 0]
    slope_samples = samples[:, 1]
    sigma_int_samples = samples[:, 2]

    intercept_median = np.median(intercept_samples)
    intercept_p16 = np.percentile(intercept_samples, 16)
    intercept_p84 = np.percentile(intercept_samples, 84)

    slope_median = np.median(slope_samples)
    slope_p16 = np.percentile(slope_samples, 16)
    slope_p84 = np.percentile(slope_samples, 84)

    sigma_int_median = np.median(sigma_int_samples)
    sigma_int_p16 = np.percentile(sigma_int_samples, 16)
    sigma_int_p84 = np.percentile(sigma_int_samples, 84)

    if make_corner:
        import corner

        figure = corner.corner(
            samples[:, :3],
            labels=["Intercept", "Slope", r"$\sigma_{\mathrm{int}}$"],
            truths=[intercept_median, slope_median, sigma_int_median],
            quantiles=[0.16, 0.5, 0.84],
            show_titles=True,
            title_kwargs={"fontsize": 12}
        )
    else:
        figure = None

    # Compute prediction bands
    x_plot_min = x_min if x_min is not None else np.min(x)
    x_plot_max = x_max if x_max is not None else np.max(x)
    x_plot = np.linspace(x_plot_min, x_plot_max, 100)

    # Compute y predictions for all samples
    y_predictions = samples[:, 0:1] + samples[:, 1:2] * x_plot  # Broadcasting

    y_median_plot = np.percentile(y_predictions, 50, axis=0)
    y_lower_plot = np.percentile(y_predictions, 16, axis=0)
    y_upper_plot = np.percentile(y_predictions, 84, axis=0)

    # Return results
    return {
        # Global parameter estimates
        'intercept_median': intercept_median,
        'intercept_err_lower': intercept_median - intercept_p16,
        'intercept_err_upper': intercept_p84 - intercept_median,
        'slope_median': slope_median,
        'slope_err_lower': slope_median - slope_p16,
        'slope_err_upper': slope_p84 - slope_median,
        'sigma_int_median': sigma_int_median,
        'sigma_int_err_lower': sigma_int_median - sigma_int_p16,
        'sigma_int_err_upper': sigma_int_p84 - sigma_int_median,

        # Prediction bands
        'x_plot': x_plot,
        'y_median': y_median_plot,
        'y_lower': y_lower_plot,
        'y_upper': y_upper_plot,

        # Diagnostics
        'corner_figure': figure,
        'samples': samples,
        'x_prior': x_prior,
        'x_prior_samples': x_prior_samples,
        'autocorr_time': tau,
        'acceptance_fraction': acc_frac,
        'converged': converged,

        # Metadata
        'n_data': n_data,
        'n_dim': n_dim,
        'n_walkers': n_walkers,
        'n_steps': n_steps,
        'burn_in': burn_in,
        'thin': thin,
        'use_split_normal_for_limits': use_split_normal_for_limits,
    }
