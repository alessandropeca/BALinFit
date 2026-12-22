"""Convergence flag of the hierarchical fitter."""

import emcee
import numpy as np
import pytest

from BALinFit import bayesian_regression_hierarchical


@pytest.mark.parametrize("slow", [None, 0, 4, -1])
@pytest.mark.parametrize("value", [1e4, np.nan])
def test_every_parameter_must_converge(monkeypatch, slow, value):
    # slow: none, a line parameter, a latent X value, the X prior width.
    def autocorr_time(self, **kwargs):
        tau = np.ones(self.ndim)
        if slow is not None:
            tau[slow] = value
        return tau

    monkeypatch.setattr(emcee.EnsembleSampler, "get_autocorr_time", autocorr_time)
    x, err = np.arange(6.0), np.full(6, 0.2)

    def fit():
        return bayesian_regression_hierarchical(
            x, x, err, err, err, err, n_walkers=24, n_steps=100, burn_in=20, thin=1,
            show_progress=False, make_corner=False, random_seed=1)

    if slow is None:
        assert fit()["converged"] is True
    else:
        with pytest.warns(RuntimeWarning, match="may not be converged"):
            assert fit()["converged"] is False
