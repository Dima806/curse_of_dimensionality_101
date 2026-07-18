"""Volume concentration: sphere-in-cube -> 0, Gaussian mass in a sqrt(dim) shell."""

from __future__ import annotations

import numpy as np

from src.geometry.volume import (
    gaussian_shell_stats,
    sphere_in_cube_ratio,
    volume_sweep,
)


def test_closed_form_matches_known_values() -> None:
    # 2D: pi/4 ~ 0.785 ; 3D: (4/3)pi(1/2)^3 = pi/6 ~ 0.524.
    assert abs(sphere_in_cube_ratio(2) - np.pi / 4) < 1e-9
    assert abs(sphere_in_cube_ratio(3) - np.pi / 6) < 1e-9


def test_closed_form_decreases_to_zero() -> None:
    vals = [sphere_in_cube_ratio(d) for d in (2, 3, 5, 10, 20, 50)]
    assert all(a > b for a, b in zip(vals, vals[1:], strict=False))
    assert sphere_in_cube_ratio(50) < 1e-10


def test_monte_carlo_matches_closed_form() -> None:
    rng = np.random.default_rng(0)
    df = volume_sweep([2, 3, 10, 20], n_samples=60_000, rng=rng)
    for _, row in df.iterrows():
        assert abs(row["monte_carlo"] - row["closed_form"]) < 0.02


def test_gaussian_mass_sits_in_sqrt_dim_shell() -> None:
    rng = np.random.default_rng(0)
    for dim in (50, 100, 500):
        stats = gaussian_shell_stats(dim, 4_000, rng)
        # Mean radius concentrates at sqrt(dim)...
        assert abs(stats["mean_radius"] - np.sqrt(dim)) < 0.5
        # ...in a shell that gets relatively thinner as dimension grows.
        assert stats["std_radius"] / stats["mean_radius"] < 0.15
