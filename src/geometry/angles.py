"""Orthogonality: random high-dimensional vectors are nearly perpendicular.

Draw random vectors and measure the pairwise angles between them. In low
dimensions the angles are spread out; as dimension grows the distribution
collapses onto 90 degrees. This is why "everything is far from everything" and
why dot-product intuition from 3D misleads: two random directions in high
dimensions are almost surely orthogonal.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pandas as pd

FloatArray = npt.NDArray[np.float64]


def _unit_vectors(dim: int, n_vectors: int, rng: np.random.Generator) -> FloatArray:
    """Return ``n_vectors`` random unit vectors, isotropic on the sphere in ``dim`` dims."""
    v = rng.standard_normal((n_vectors, dim))
    norms = np.linalg.norm(v, axis=1, keepdims=True)
    return (v / norms).astype(np.float64)


def pairwise_angles(
    dim: int,
    n_vectors: int = 500,
    rng: np.random.Generator | None = None,
) -> FloatArray:
    """Angles in degrees between all distinct pairs of random unit vectors."""
    rng = rng or np.random.default_rng()
    v = _unit_vectors(dim, n_vectors, rng)
    cosines = v @ v.T
    iu = np.triu_indices(n_vectors, k=1)
    pair_cos = np.clip(cosines[iu], -1.0, 1.0)
    return np.degrees(np.arccos(pair_cos)).astype(np.float64)


def mean_pairwise_angle(
    dim: int,
    n_vectors: int = 500,
    rng: np.random.Generator | None = None,
) -> float:
    """Mean pairwise angle (degrees). Approaches 90 as dimension grows."""
    return float(np.mean(pairwise_angles(dim, n_vectors, rng)))


def angle_sweep(
    dimensions: list[int],
    n_vectors: int = 500,
    rng: np.random.Generator | None = None,
) -> pd.DataFrame:
    """Mean and std of pairwise angles across dimensions.

    Returns columns ``dim``, ``mean_angle``, ``std_angle``. As dimension grows,
    ``mean_angle`` -> 90 and ``std_angle`` -> 0.
    """
    rng = rng or np.random.default_rng()
    rows = []
    for dim in dimensions:
        angles = pairwise_angles(dim, n_vectors, rng)
        rows.append(
            {
                "dim": dim,
                "mean_angle": float(np.mean(angles)),
                "std_angle": float(np.std(angles)),
            }
        )
    return pd.DataFrame(rows)
