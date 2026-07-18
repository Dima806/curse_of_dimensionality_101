"""Orthogonality: random vectors concentrate at 90 degrees as dimension grows."""

from __future__ import annotations

import numpy as np

from src.geometry.angles import angle_sweep, mean_pairwise_angle


def test_mean_angle_is_near_90_in_every_dimension() -> None:
    # The mean pairwise angle is ~90 at all dimensions; the spread is what changes.
    for dim in (2, 10, 100, 1000):
        angle = mean_pairwise_angle(dim, 300, np.random.default_rng(0))
        assert abs(angle - 90.0) < 3.0


def test_angle_spread_collapses_with_dimension() -> None:
    df = angle_sweep([2, 5, 20, 100, 500], 300, np.random.default_rng(0))
    spread = df["std_angle"].to_numpy()
    # Spread strictly decreases: angles pile up onto 90 degrees.
    assert np.all(np.diff(spread) < 0)
    # In high dimensions almost every pair is within a few degrees of orthogonal.
    assert spread[-1] < 10.0
