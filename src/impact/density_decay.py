"""Kernel density estimation degrades with dimension at fixed sample size.

We sample from a known standard Gaussian, fit a KDE, and measure how far the
KDE's held-out negative log-likelihood sits above the *true* model's NLL. That
excess grows with dimension: to keep a density estimate accurate you need
exponentially more data, which is why nonparametric density methods do not scale.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KernelDensity


def _true_gaussian_nll(x: np.ndarray) -> float:
    """Mean negative log-likelihood of ``x`` under the true standard normal."""
    dim = x.shape[1]
    log_density = -0.5 * dim * np.log(2.0 * np.pi) - 0.5 * np.sum(x**2, axis=1)
    return float(-np.mean(log_density))


def kde_error_at_dimension(
    dim: int,
    n_samples: int = 600,
    bandwidth: str | float = "scott",
    test_size: float = 0.3,
    seed: int = 42,
) -> dict[str, float]:
    """Excess held-out NLL of a KDE over the true Gaussian, at ``dim`` dimensions."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n_samples, dim))
    x_train, x_test = train_test_split(x, test_size=test_size, random_state=seed)

    kde = KernelDensity(bandwidth=bandwidth)
    kde.fit(x_train)
    kde_nll = float(-np.mean(kde.score_samples(x_test)))
    true_nll = _true_gaussian_nll(x_test)

    return {
        "dim": float(dim),
        "kde_nll": kde_nll,
        "true_nll": true_nll,
        "excess_nll": kde_nll - true_nll,
    }


def density_decay_sweep(
    dimensions: list[int],
    n_samples: int = 600,
    bandwidth: str | float = "scott",
    test_size: float = 0.3,
    seed: int = 42,
) -> pd.DataFrame:
    """KDE excess NLL vs dimension.

    Returns columns ``dim``, ``kde_nll``, ``true_nll``, ``excess_nll``. The
    ``excess_nll`` column climbs with dimension — the density-estimation curse.
    """
    rows = [
        kde_error_at_dimension(
            dim=dim,
            n_samples=n_samples,
            bandwidth=bandwidth,
            test_size=test_size,
            seed=seed,
        )
        for dim in dimensions
    ]
    return pd.DataFrame(rows)
