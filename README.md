# **BALinFit: Bayesian Linear Regression with Asymmetric Errors**

**BALinFit** fits Bayesian linear regressions with asymmetric uncertainties in X and Y. The default fitter marginalizes latent X values using a Gaussian mixture approximation. A hierarchical fitter samples latent X values directly. Both use [`emcee`](https://emcee.readthedocs.io/en/stable/index.html) for MCMC sampling.

If you use this software, please [cite our paper (Peca+25b)](https://ui.adsabs.harvard.edu/abs/2025arXiv250710674P/exportcitation).

## 🚀 Enjoy Bayesian regression with asymmetric errors! 🚀

---

## **✨ Features**

| Feature | Supported |
|---------|-----------|
| Asymmetric errors in Y | ✅ |
| Asymmetric errors in X | ✅ |
| Upper limits in Y | ✅ |
| Lower limits in Y | ✅ |
| Upper limits in X | ✅ (both fitters) |
| Lower limits in X | ✅ (both fitters) |
| Intrinsic scatter (fitted) | ✅ |
| Student-t, Laplace, and outlier error models | ✅ (marginalized) |
| Poisson and exponential Y likelihoods | ✅ (marginalized) |

---

## **📥 Installation**

You can install **BALinFit** directly from GitHub:

### 🔹 Option 1: Install via `pip`
```bash
pip install git+https://github.com/alessandropeca/BALinFit.git
```

### 🔹 Option 2: Clone and Install Locally
```bash
git clone https://github.com/alessandropeca/BALinFit.git
cd BALinFit
pip install .
```

### 📚 Dependencies
```
numpy, scipy, emcee, corner, matplotlib
```

---

## **🔧 Quick Start**

```python
import numpy as np
from BALinFit import bayesian_regression

# Your data with asymmetric errors
x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
y = np.array([2.1, 4.2, 5.8, 8.1, 10.2])

# Asymmetric errors (lower, upper)
x_err_lower = np.array([0.1, 0.12, 0.1, 0.15, 0.1])
x_err_upper = np.array([0.15, 0.1, 0.12, 0.1, 0.18])
y_err_lower = np.array([0.2, 0.25, 0.2, 0.3, 0.2])
y_err_upper = np.array([0.3, 0.2, 0.28, 0.2, 0.35])

# Run the fit
results = bayesian_regression(
    x, y,
    x_err_lower, x_err_upper,
    y_err_lower, y_err_upper,
    n_steps=5000,
    burn_in=1000
)

# Print results
print(f"Slope: {results['slope_median']:.3f} "
      f"+{results['slope_err_upper']:.3f} "
      f"-{results['slope_err_lower']:.3f}")
print(f"Intercept: {results['intercept_median']:.3f} "
      f"+{results['intercept_err_upper']:.3f} "
      f"-{results['intercept_err_lower']:.3f}")
print(f"Intrinsic scatter: {results['sigma_int_median']:.3f}")
```

Error bars describe where the true value lies relative to the observed one, as in a
published `5.0 +0.9 −0.3`: a large upper error means the truth may be higher.

---

## **📊 With Upper/Lower Limits**

```python
# Some Y values are upper limits (censored data)
y_upper_limits = np.array([False, False, True, False, False])

results = bayesian_regression(
    x, y,
    x_err_lower, x_err_upper,
    y_err_lower, y_err_upper,
    y_upper_limits=y_upper_limits,
    n_steps=5000
)
```

---

## **📈 Plotting Results**

```python
import matplotlib.pyplot as plt

# Data with asymmetric error bars
plt.errorbar(x, y,
             xerr=[x_err_lower, x_err_upper],
             yerr=[y_err_lower, y_err_upper],
             fmt='o', label='Data', capsize=3)

# Best fit and confidence band
plt.plot(results['x_plot'], results['y_median'], 'r-', label='Best fit')
plt.fill_between(results['x_plot'], results['y_lower'], results['y_upper'],
                 alpha=0.3, color='red', label='68% CI')

plt.xlabel('X')
plt.ylabel('Y')
plt.legend()
plt.show()

# Corner plot is automatically generated
results['corner_figure'].savefig('corner.png')
```

---

## **⚙️ Key Parameters**

| Parameter | Default | Description |
|-----------|---------|-------------|
| `n_steps` | 5000 | MCMC steps per walker |
| `burn_in` | 1000 | Steps to discard as burn-in |
| `n_walkers` | 32 | Number of MCMC walkers |
| `thin` | 10 | Thinning factor for the chain |
| `prior_slope` | (-100, 100) | Uniform prior bounds for slope |
| `prior_intercept` | (-100, 100) | Uniform prior bounds for intercept |
| `prior_sigma_int` | (0, 10) | Uniform prior bounds for intrinsic scatter |
| `x_prior` | "gaussian" | Prior on true X: "gaussian" (fitted mean and width) or "flat" |
| `make_corner` | True | Whether to create a corner plot |
| `show_progress` | True | Whether to show progress bar |
| `random_seed` | None | Random seed for reproducibility |

---

## **📖 Documentation**

For detailed documentation, see:
- **[User Manual](MANUAL.md)** - Complete guide with examples

---

## **🔬 How It Works**

The linear model is `Y_model = intercept + slope × X_true`. The default
fitter integrates over latent X using Gaussian mixtures and adds intrinsic
scatter to the Y component variances. True X values share a Gaussian prior
fitted with the line, which avoids a slope biased toward zero. It supports censored X and Y values.
For X limits it uses bounded numerical integration, so check sensitivity to
the integration range and number of nodes.

Use `bayesian_regression_hierarchical` to sample latent X values with
split-normal measurement errors. The default fitter also supports
`SplitStudentT`, `SplitLaplace`, `OutlierMixture`, and count or positive-Y
likelihoods. Student-t and Laplace use a finite Gaussian approximation, so
their far tails are approximate. See the [manual](MANUAL.md) for details.

---

## **📄 License**

MIT License

---

## **📧 Contact**

For questions or issues, please open an issue on GitHub.
