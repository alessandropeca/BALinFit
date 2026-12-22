"""Benchmark BALinFit against a plain emcee baseline.

Reproduces the comparison in ``example_notebook.ipynb`` and adds an
X-upper-limit scenario that the v0.3.x marginalized path could not fit.

Metrics reported per method:
- Wall-clock time
- Bias |estimate - truth| for intercept, slope, sigma_int
- Whether the truth lies in the 16-84% credible interval
"""
import time
import warnings
import numpy as np
import emcee

from BALinFit import (
    bayesian_regression,
    bayesian_regression_hierarchical,
    SplitNormal,
)

warnings.filterwarnings("ignore")

TRUE_INTERCEPT = 2.0
TRUE_SLOPE = 1.5
TRUE_SIGMA_INT = 0.3
N_POINTS = 30
N_STEPS = 5000
BURN_IN = 1000


def sample_split_normal(true_val, sigma_low, sigma_high, rng):
    """Draw an observation whose error bars locate the truth: truth = obs + error."""
    p_low = sigma_low / (sigma_low + sigma_high)
    if rng.random() < p_low:
        return true_val + abs(rng.normal(0, sigma_low))
    return true_val - abs(rng.normal(0, sigma_high))


def make_data(seed=42, n=N_POINTS):
    rng = np.random.default_rng(seed)
    x_true = np.linspace(0, 5, n)
    y_true = TRUE_INTERCEPT + TRUE_SLOPE * x_true + rng.normal(0, TRUE_SIGMA_INT, n)
    x_err_lower = np.abs(rng.normal(0.08, 0.02, n))
    x_err_upper = np.abs(rng.normal(0.25, 0.05, n))
    y_err_lower = np.abs(rng.normal(0.12, 0.03, n))
    y_err_upper = np.abs(rng.normal(0.35, 0.07, n))
    x_obs = np.array([sample_split_normal(x_true[i], x_err_lower[i], x_err_upper[i], rng)
                      for i in range(n)])
    y_obs = np.array([sample_split_normal(y_true[i], y_err_lower[i], y_err_upper[i], rng)
                      for i in range(n)])
    return x_obs, y_obs, x_err_lower, x_err_upper, y_err_lower, y_err_upper


def run_standard_emcee(x_obs, y_obs, y_err_lower, y_err_upper, seed=42):
    rng = np.random.default_rng(seed)

    def log_lik(theta, x, y, y_err):
        i, s, si = theta
        model = i + s * x
        var = y_err ** 2 + si ** 2
        return -0.5 * np.sum((y - model) ** 2 / var + np.log(2 * np.pi * var))

    def log_prior(theta):
        i, s, si = theta
        if -10 < i < 20 and -10 < s < 10 and 0 < si < 10:
            return 0.0
        return -np.inf

    def log_prob(theta, x, y, y_err):
        lp = log_prior(theta)
        if not np.isfinite(lp):
            return -np.inf
        return lp + log_lik(theta, x, y, y_err)

    y_err_avg = 0.5 * (y_err_lower + y_err_upper)
    n_walkers, n_dim = 32, 3
    pos = np.array([1.5, 1.0, 0.3]) + 0.1 * rng.standard_normal((n_walkers, n_dim))
    pos[:, 2] = np.abs(pos[:, 2])

    t0 = time.time()
    sampler = emcee.EnsembleSampler(n_walkers, n_dim, log_prob,
                                    args=(x_obs, y_obs, y_err_avg))
    sampler.run_mcmc(pos, N_STEPS, progress=False)
    dt = time.time() - t0
    samples = sampler.get_chain(discard=BURN_IN, thin=10, flat=True)
    return dt, samples


def summarize_samples(samples):
    """Return median, ±1σ, and whether truth is in [16, 84] for each param."""
    out = {}
    for i, (name, truth) in enumerate([
        ('intercept', TRUE_INTERCEPT), ('slope', TRUE_SLOPE), ('sigma_int', TRUE_SIGMA_INT)
    ]):
        p16, p50, p84 = np.percentile(samples[:, i], [16, 50, 84])
        out[name] = {
            'median': p50,
            'err_lo': p50 - p16,
            'err_hi': p84 - p50,
            'bias': p50 - truth,
            'inside_68': p16 <= truth <= p84,
        }
    return out


def summarize_bali(res):
    out = {}
    for name, truth in [('intercept', TRUE_INTERCEPT), ('slope', TRUE_SLOPE),
                        ('sigma_int', TRUE_SIGMA_INT)]:
        med = res[f'{name}_median']
        lo = res[f'{name}_err_lower']
        hi = res[f'{name}_err_upper']
        out[name] = {
            'median': med,
            'err_lo': lo,
            'err_hi': hi,
            'bias': med - truth,
            'inside_68': (med - lo) <= truth <= (med + hi),
        }
    return out


def report(name, dt, summary):
    print(f"\n{name}: {dt:.2f}s")
    for k in ('intercept', 'slope', 'sigma_int'):
        s = summary[k]
        tag = "OK " if s['inside_68'] else "!! "
        print(f"  {tag}{k:9s} = {s['median']:+.3f} -{s['err_lo']:.3f}/+{s['err_hi']:.3f}  "
              f"(bias={s['bias']:+.3f}, inside 68%? {s['inside_68']})")


def main():
    print("=" * 78)
    print("BENCHMARK 1: standard data (no limits)")
    print(f"true: intercept={TRUE_INTERCEPT}, slope={TRUE_SLOPE}, sigma_int={TRUE_SIGMA_INT}")
    print("=" * 78)

    x_obs, y_obs, xel, xeh, yel, yeh = make_data(seed=42)

    # 1. Standard emcee (ignores asymmetry)
    dt_emcee, samples_emcee = run_standard_emcee(x_obs, y_obs, yel, yeh)
    report("Standard emcee (symmetric, avg errors)", dt_emcee, summarize_samples(samples_emcee))

    # 2. BALinFit marginalized v0.4 with SplitNormal (default)
    t0 = time.time()
    r_marg = bayesian_regression(
        x_obs, y_obs, xel, xeh, yel, yeh,
        n_walkers=32, n_steps=N_STEPS, burn_in=BURN_IN,
        show_progress=False, random_seed=42,
    )
    dt_marg = time.time() - t0
    report("BALinFit Marginalized (SplitNormal)", dt_marg, summarize_bali(r_marg))

    # 3. BALinFit hierarchical (split-normal exact)
    t0 = time.time()
    r_hier = bayesian_regression_hierarchical(
        x_obs, y_obs, xel, xeh, yel, yeh,
        n_walkers=100, n_steps=N_STEPS, burn_in=2000,
        show_progress=False, random_seed=42,
    )
    dt_hier = time.time() - t0
    report("BALinFit Hierarchical (SplitNormal exact)", dt_hier, summarize_bali(r_hier))

    # ------------------------------------------------------------------
    print()
    print("=" * 78)
    print("BENCHMARK 2: X upper limits (last 3 points)")
    print("This scenario requires v0.4's marginalized X-limit quadrature.")
    print("=" * 78)

    x_obs2, y_obs2, xel2, xeh2, yel2, yeh2 = make_data(seed=42)
    x_upper = np.zeros(N_POINTS, dtype=bool)
    x_upper[-3:] = True

    # Standard emcee can't handle X limits, but we run it for reference
    # (treating limit points as detections with their reported x_obs).
    dt_em2, samp_em2 = run_standard_emcee(x_obs2, y_obs2, yel2, yeh2)
    report("Standard emcee (no X-limit support; treated as detections)",
           dt_em2, summarize_samples(samp_em2))

    t0 = time.time()
    r_marg2 = bayesian_regression(
        x_obs2, y_obs2, xel2, xeh2, yel2, yeh2,
        x_upper_limits=x_upper,
        n_walkers=32, n_steps=N_STEPS, burn_in=BURN_IN,
        show_progress=False, random_seed=42,
    )
    dt_marg2 = time.time() - t0
    report("BALinFit Marginalized v0.4 (X-upper-limits via quadrature)",
           dt_marg2, summarize_bali(r_marg2))

    t0 = time.time()
    r_hier2 = bayesian_regression_hierarchical(
        x_obs2, y_obs2, xel2, xeh2, yel2, yeh2,
        x_upper_limits=x_upper,
        n_walkers=100, n_steps=N_STEPS, burn_in=2000,
        show_progress=False, random_seed=42,
    )
    dt_hier2 = time.time() - t0
    report("BALinFit Hierarchical (X-upper-limits native)",
           dt_hier2, summarize_bali(r_hier2))


if __name__ == "__main__":
    main()
