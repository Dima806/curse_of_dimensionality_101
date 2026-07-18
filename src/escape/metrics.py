"""Distance metrics that degrade more gracefully than Euclidean.

Cosine similarity and fractional L-p distances (p < 1) concentrate more slowly
than Euclidean distance, so the near/far ratio climbs less steeply with
dimension. The caveat, stated plainly: they *soften* the curse, they do not
solve it. The real fix is low intrinsic dimension (see ``intrinsic_dim``).
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy.spatial.distance import cdist

FloatArray = npt.NDArray[np.float64]


def fractional_distances(a: FloatArray, b: FloatArray, p: float = 0.5) -> FloatArray:
    """Fractional L-p 'distance' matrix: ``(sum |a_i - b_i|^p)^(1/p)`` with p < 1.

    Not a true metric (triangle inequality fails for p < 1) but it concentrates
    less than Euclidean, which is exactly why it is of interest here.
    """
    diff = np.abs(a[:, None, :] - b[None, :, :])
    return np.power(np.sum(np.power(diff, p), axis=2), 1.0 / p).astype(np.float64)


def _distance_matrix(
    queries: FloatArray,
    points: FloatArray,
    metric: str,
    p: float,
) -> FloatArray:
    if metric == "euclidean":
        return cdist(queries, points, metric="euclidean").astype(np.float64)
    if metric == "cosine":
        return cdist(queries, points, metric="cosine").astype(np.float64)
    if metric == "fractional":
        return fractional_distances(queries, points, p=p)
    raise ValueError(f"unknown metric: {metric!r}")


def metric_near_far_ratio(
    dim: int,
    metric: str = "euclidean",
    p: float = 0.5,
    n_points: int = 500,
    n_queries: int = 100,
    rng: np.random.Generator | None = None,
) -> float:
    """Near/far distance ratio under a chosen metric on uniform data."""
    rng = rng or np.random.default_rng()
    points = rng.random((n_points, dim))
    queries = rng.random((n_queries, dim))
    dists = _distance_matrix(queries, points, metric, p)
    nearest = dists.min(axis=1)
    farthest = dists.max(axis=1)
    return float(np.mean(nearest / farthest))


def compare_metrics_sweep(
    dimensions: list[int],
    p: float = 0.5,
    n_points: int = 500,
    n_queries: int = 100,
    rng: np.random.Generator | None = None,
) -> pd.DataFrame:
    """Near/far ratio for Euclidean, cosine, and fractional L-p across dimensions.

    Returns columns ``dim``, ``euclidean``, ``cosine``, ``fractional``. Cosine and
    fractional climb toward 1 more slowly than Euclidean.
    """
    rng = rng or np.random.default_rng()
    rows = []
    for dim in dimensions:
        rows.append(
            {
                "dim": dim,
                "euclidean": metric_near_far_ratio(dim, "euclidean", p, n_points, n_queries, rng),
                "cosine": metric_near_far_ratio(dim, "cosine", p, n_points, n_queries, rng),
                "fractional": metric_near_far_ratio(
                    dim, "fractional", p, n_points, n_queries, rng
                ),
            }
        )
    return pd.DataFrame(rows)
