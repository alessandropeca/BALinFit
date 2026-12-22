# **BALinFit: Bayesian Linear Regression with Asymmetric Errors**

**BALinFit** fits a straight line to data with asymmetric errors in X and Y, upper and lower limits, and intrinsic scatter, using MCMC ([`emcee`](https://emcee.readthedocs.io/en/stable/index.html)).

If you use this software, please [cite our paper (Peca+25b)](https://ui.adsabs.harvard.edu/abs/2025arXiv250710674P/exportcitation).

## 🚀 Enjoy Bayesian regression with asymmetric errors! 🚀

---

## **✨ Features**

- Asymmetric errors in X and Y
- Upper and lower limits in X and Y
- Fitted intrinsic scatter
- Outlier-robust error models (Student-t, Laplace, outlier mixture)
- Poisson and exponential likelihoods for Y (experimental)

---

## **📥 Installation**

```bash
pip install git+https://github.com/alessandropeca/BALinFit.git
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

results = bayesian_regression(
    x, y,
    x_err_lower, x_err_upper,
    y_err_lower, y_err_upper
)

for name in ("slope", "intercept", "sigma_int"):
    print(f"{name}: {results[name + '_median']:.3f} "
          f"+{results[name + '_err_upper']:.3f} -{results[name + '_err_lower']:.3f}")
```

Error bars describe where the true value lies relative to the observed one, as in a
published `5.0 +0.9 −0.3`: a large upper error means the truth may be higher.

---

## **📊 Upper and Lower Limits**

Put the limit value in `x` or `y` and flag it:

```python
y_upper_limits = np.array([False, False, True, False, False])

results = bayesian_regression(
    x, y,
    x_err_lower, x_err_upper,
    y_err_lower, y_err_upper,
    y_upper_limits=y_upper_limits
)
```

`y_lower_limits`, `x_upper_limits` and `x_lower_limits` work the same way.

---

## **📈 Plotting Results**

```python
import matplotlib.pyplot as plt

plt.errorbar(x, y,
             xerr=[x_err_lower, x_err_upper],
             yerr=[y_err_lower, y_err_upper],
             fmt='o', capsize=3)
plt.plot(results['x_plot'], results['y_median'], 'r-', label='Best fit')
plt.fill_between(results['x_plot'], results['y_lower'], results['y_upper'],
                 alpha=0.3, color='red', label='68% CI')
plt.legend()
plt.show()

results['corner_figure'].savefig('corner.png')
```

---

## **📖 Documentation**

- **[User Manual](MANUAL.md)**: all options, error models, the hierarchical fitter, and the maths
- **[Example notebook](example_notebook.ipynb)**: worked examples and comparisons
- **[Changelog](CHANGELOG.md)**: read this if you are upgrading, as v0.5 changes results and removes `bayesian_regression_mcmc`

---

## **📄 License**

[MIT License](LICENSE)

---

## **📧 Contact**

For questions or issues, please open an issue on GitHub.
