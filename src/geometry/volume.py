"""Volume concentration: cubes are all corners, Gaussians live in a shell.

Two facts that break low-dimensional intuition:

1. The ratio of the inscribed sphere's volume to the enclosing unit cube goes to
   zero as dimension rises (0.79 in 2D, 0.52 in 3D, ~0.0025 in 10D, ~0 by 20D).
   Almost all of a high-dimensional cube's volume is in its corners, where a
   ball never reaches.
2. For a standard high-dimensional Gaussian, the distance from the origin
   concentrates in a thin shell at radius ~ sqrt(dim). The mode of the *density*
   is the centre, but essentially no probability mass is there.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy.special import gammaln

FloatArray = npt.NDArray[np.float64]


def sphere_in_cube_ratio(dim: int) -> float:
    """Closed-form ratio: volume of the inscribed sphere / volume of unit cube.

    The unit cube ``[0, 1]^dim`` has volume 1. The largest inscribed sphere has
    radius 1/2, so the ratio is ``V_dim(1/2) = pi**(d/2) / (Gamma(d/2 + 1) * 2**d)``.
    Computed via ``gammaln`` to stay stable into high dimensions.
    """
    d = float(dim)
    log_ratio = (d / 2.0) * np.log(np.pi) - gammaln(d / 2.0 + 1.0) - d * np.log(2.0)
    return float(np.exp(log_ratio))


def sphere_in_cube_monte_carlo(
    dim: int,
    n_samples: int = 50_000,
    rng: np.random.Generator | None = None,
) -> float:
    """Monte-Carlo estimate of the sphere-in-cube ratio.

    Sample uniformly in the unit cube and measure the fraction lying within the
    inscribed sphere (distance <= 1/2 from the centre). Validates the closed form.
    """
    rng = rng or np.random.default_rng()
    points = rng.random((n_samples, dim))
    inside = np.linalg.norm(points - 0.5, axis=1) <= 0.5
    return float(np.mean(inside))


def gaussian_shell_radii(
    dim: int,
    n_samples: int = 5_000,
    rng: np.random.Generator | None = None,
) -> FloatArray:
    """Distances from the origin of ``n_samples`` standard-normal points in ``dim`` dims."""
    rng = rng or np.random.default_rng()
    points = rng.standard_normal((n_samples, dim))
    return np.linalg.norm(points, axis=1).astype(np.float64)


def gaussian_shell_stats(
    dim: int,
    n_samples: int = 5_000,
    rng: np.random.Generator | None = None,
) -> dict[str, float]:
    """Summary of the Gaussian shell: empirical mean/std radius vs the sqrt(dim) prediction."""
    radii = gaussian_shell_radii(dim, n_samples, rng)
    return {
        "dim": float(dim),
        "mean_radius": float(np.mean(radii)),
        "std_radius": float(np.std(radii)),
        "predicted_radius": float(np.sqrt(dim)),
    }


def volume_sweep(
    dimensions: list[int],
    n_samples: int = 50_000,
    rng: np.random.Generator | None = None,
) -> pd.DataFrame:
    """Closed-form and Monte-Carlo sphere-in-cube ratios across dimensions.

    Returns columns ``dim``, ``closed_form``, ``monte_carlo``.
    """
    rng = rng or np.random.default_rng()
    rows = []
    for dim in dimensions:
        rows.append(
            {
                "dim": dim,
                "closed_form": sphere_in_cube_ratio(dim),
                "monte_carlo": sphere_in_cube_monte_carlo(dim, n_samples, rng),
            }
        )
    return pd.DataFrame(rows)
