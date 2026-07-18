"""Distance concentration: near/far ratio -> 1, relative contrast -> 0."""

from __future__ import annotations

import numpy as np

from src.geometry.concentration import (
    concentration_sweep,
    near_far_ratio,
    relative_contrast,
)

SEED = 42


def _rng() -> np.random.Generator:
    return np.random.default_rng(SEED)


def test_ratio_is_small_in_low_dimension() -> None:
    # In 2D the nearest neighbour is far closer than the farthest.
    assert near_far_ratio(2, 300, 100, _rng()) < 0.15


def test_ratio_is_large_in_high_dimension() -> None:
    # By 1000D the nearest is barely closer than the farthest.
    assert near_far_ratio(1000, 300, 100, _rng()) > 0.85


def test_ratio_approaches_one() -> None:
    # For uniform data the ratio exceeds 0.95 once the dimension is high enough
    # (~0.90 at 1000D, crossing 0.95 by a few thousand dimensions).
    assert near_far_ratio(5000, 100, 60, _rng()) > 0.95


def test_ratio_increases_monotonically_with_dimension() -> None:
    df = concentration_sweep([2, 5, 10, 50, 100, 500, 1000], 300, 100, _rng())
    ratios = df["near_far_ratio"].to_numpy()
    assert np.all(np.diff(ratios) > 0)


def test_relative_contrast_collapses() -> None:
    low_dim = relative_contrast(2, 300, 100, _rng())
    high_dim = relative_contrast(1000, 300, 100, _rng())
    assert low_dim > 5.0
    assert high_dim < 0.3
    assert high_dim < low_dim
