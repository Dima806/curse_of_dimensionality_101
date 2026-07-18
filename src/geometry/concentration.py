"""Distance concentration: the headline effect.

As dimension grows, the distance from a query point to its *nearest* neighbour
and to its *farthest* neighbour converge. The near/far ratio climbs toward 1.0
and the relative contrast collapses toward 0, so "nearest neighbour" stops
meaning anything.

All measured from scratch: uniform random points in the unit cube, Minkowski
distances, averaged over many queries.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy.spatial.distance import cdist

FloatArray = npt.NDArray[np.float64]


def _distances(
    dim: int,
    n_points: int,
    n_queries: int,
    rng: np.random.Generator,
    p: float = 2.0,
) -> FloatArray:
    """Return the (n_queries, n_points) distance matrix for fresh uniform data."""
    points = rng.random((n_points, dim))
    queries = rng.random((n_queries, dim))
    if p == 2.0:
        dists = cdist(queries, points, metric="euclidean")
    else:
        dists = cdist(queries, points, metric="minkowski", p=p)
    return dists.astype(np.float64)


def near_far_ratio(
    dim: int,
    n_points: int = 500,
    n_queries: int = 200,
    rng: np.random.Generator | None = None,
    p: float = 2.0,
) -> float:
    """Mean over queries of ``nearest_distance / farthest_distance``.

    Small in low dimensions (nearest is much closer than farthest); approaches
    1.0 in high dimensions (nearest is barely closer than farthest).
    """
    rng = rng or np.random.default_rng()
    dists = _distances(dim, n_points, n_queries, rng, p)
    nearest = dists.min(axis=1)
    farthest = dists.max(axis=1)
    return float(np.mean(nearest / farthest))


def relative_contrast(
    dim: int,
    n_points: int = 500,
    n_queries: int = 200,
    rng: np.random.Generator | None = None,
    p: float = 2.0,
) -> float:
    """Mean over queries of ``(farthest - nearest) / nearest``.

    This is the signal a distance-based method has to work with. It collapses
    toward 0 as dimension grows.
    """
    rng = rng or np.random.default_rng()
    dists = _distances(dim, n_points, n_queries, rng, p)
    nearest = dists.min(axis=1)
    farthest = dists.max(axis=1)
    return float(np.mean((farthest - nearest) / nearest))


def near_far_ratio_matrix(
    x: FloatArray,
    n_queries: int = 200,
    rng: np.random.Generator | None = None,
    p: float = 2.0,
) -> float:
    """Near/far ratio measured on an arbitrary feature matrix ``x``.

    The one-number diagnostic from the checklist: sample query rows, measure each
    one's nearest and farthest distance to the other rows (excluding itself), and
    average the ratio. A value near 1.0 means distances on this data carry almost
    no contrast — distance-based methods are running near blind.
    """
    rng = rng or np.random.default_rng()
    n = x.shape[0]
    n_queries = min(n_queries, n)
    idx = rng.choice(n, size=n_queries, replace=False)
    if p == 2.0:
        dists = cdist(x[idx], x, metric="euclidean")
    else:
        dists = cdist(x[idx], x, metric="minkowski", p=p)
    # Blank out each query's distance to itself so "nearest" is a real neighbour.
    dists[np.arange(n_queries), idx] = np.nan
    nearest = np.nanmin(dists, axis=1)
    farthest = np.nanmax(dists, axis=1)
    return float(np.mean(nearest / farthest))


def concentration_sweep(
    dimensions: list[int],
    n_points: int = 500,
    n_queries: int = 200,
    rng: np.random.Generator | None = None,
    p: float = 2.0,
) -> pd.DataFrame:
    """Compute the near/far ratio and relative contrast across dimensions.

    Returns a DataFrame with columns ``dim``, ``near_far_ratio``,
    ``relative_contrast`` — one row per dimension.
    """
    rng = rng or np.random.default_rng()
    rows = []
    for dim in dimensions:
        dists = _distances(dim, n_points, n_queries, rng, p)
        nearest = dists.min(axis=1)
        farthest = dists.max(axis=1)
        rows.append(
            {
                "dim": dim,
                "near_far_ratio": float(np.mean(nearest / farthest)),
                "relative_contrast": float(np.mean((farthest - nearest) / nearest)),
            }
        )
    return pd.DataFrame(rows)
