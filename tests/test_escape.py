"""Escape hatch: intrinsic dimension is far below ambient; cosine concentrates slower."""

from __future__ import annotations

import numpy as np

from src.escape.intrinsic_dim import estimate_intrinsic_dim
from src.escape.metrics import compare_metrics_sweep
from src.escape.reduction import pca_explained_variance, pca_reduce


def test_intrinsic_dimension_far_below_ambient() -> None:
    rng = np.random.default_rng(0)
    plane = rng.standard_normal((500, 3))
    x = np.hstack([plane, np.zeros((500, 27))])  # 3D signal living in 30D
    est = estimate_intrinsic_dim(x)
    assert est["ambient"] == 30.0
    assert est["id_high"] < 6.0  # both estimators land well below 30
    assert 1.5 < est["mle"] < 6.0


def test_pca_recovers_linear_subspace() -> None:
    rng = np.random.default_rng(0)
    latent = rng.standard_normal((300, 2))
    x = latent @ rng.standard_normal((2, 12))  # rank-2 data embedded in 12D
    reduced = pca_reduce(x, 2)
    assert reduced.shape == (300, 2)
    # Two components capture essentially all the variance.
    assert pca_explained_variance(x, 3)[1] > 0.99


def test_cosine_concentrates_slower_than_euclidean() -> None:
    df = compare_metrics_sweep([500], n_points=300, n_queries=60, rng=np.random.default_rng(1))
    row = df.iloc[0]
    assert row["cosine"] < row["euclidean"]
    assert row["fractional"] < row["euclidean"]
