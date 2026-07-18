"""Intrinsic dimension estimation: the escape hatch.

Real high-dimensional data almost always lives on a low-dimensional surface
inside the ambient space, so the curse applies to the *ambient* dimension, not
the *intrinsic* one. Two estimators are provided (Levina-Bickel MLE and TwoNN);
estimators are noisy, so callers should report a range, not a point.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from sklearn.neighbors import NearestNeighbors

FloatArray = npt.NDArray[np.float64]
_EPS = 1e-12


def mle_intrinsic_dim(x: FloatArray, k: int = 10) -> float:
    """Levina-Bickel maximum-likelihood intrinsic-dimension estimate.

    Averages the per-point MLE ``m_k(x) = [ (1/(k-1)) sum_j log(T_k / T_j) ]^-1``
    over all points, where ``T_j`` is the distance to the j-th neighbour.
    """
    nn = NearestNeighbors(n_neighbors=k + 1)
    nn.fit(x)
    distances, _ = nn.kneighbors(x)
    # Drop the self-distance (column 0); keep k neighbour distances.
    neighbour_dist = np.maximum(distances[:, 1:], _EPS)
    t_k = neighbour_dist[:, -1][:, None]
    log_ratios = np.log(t_k / neighbour_dist[:, :-1])
    per_point = (k - 1) / np.sum(log_ratios, axis=1)
    per_point = per_point[np.isfinite(per_point)]
    return float(np.mean(per_point))


def twonn_intrinsic_dim(x: FloatArray, discard_fraction: float = 0.1) -> float:
    """TwoNN intrinsic-dimension estimate (Facco et al., 2017).

    Uses only the ratio of the second- to first-nearest-neighbour distance per
    point, then fits ``d`` from the empirical CDF of those ratios.
    """
    nn = NearestNeighbors(n_neighbors=3)
    nn.fit(x)
    distances, _ = nn.kneighbors(x)
    r1 = np.maximum(distances[:, 1], _EPS)
    r2 = np.maximum(distances[:, 2], _EPS)
    mu = r2 / r1
    mu = mu[np.isfinite(mu) & (mu > 1.0)]
    mu_sorted = np.sort(mu)
    n = mu_sorted.size
    if n == 0:
        return float("nan")
    emp_cdf = np.arange(1, n + 1) / n
    keep = max(1, int(n * (1.0 - discard_fraction)))
    x_fit = np.log(mu_sorted[:keep])
    y_fit = -np.log(np.maximum(1.0 - emp_cdf[:keep], _EPS))
    denom = float(np.sum(x_fit * x_fit))
    if denom < _EPS:
        return float("nan")
    return float(np.sum(x_fit * y_fit) / denom)


def estimate_intrinsic_dim(x: FloatArray, k: int = 10) -> dict[str, float]:
    """Run both estimators and report ambient dimension plus a low/high range.

    Returns ``ambient``, ``mle``, ``twonn``, ``id_low``, ``id_high``. The robust
    claim is qualitative: the range sits far below ``ambient``.
    """
    mle = mle_intrinsic_dim(x, k=k)
    twonn = twonn_intrinsic_dim(x)
    estimates = [e for e in (mle, twonn) if np.isfinite(e)]
    return {
        "ambient": float(x.shape[1]),
        "mle": mle,
        "twonn": twonn,
        "id_low": float(min(estimates)) if estimates else float("nan"),
        "id_high": float(max(estimates)) if estimates else float("nan"),
    }
