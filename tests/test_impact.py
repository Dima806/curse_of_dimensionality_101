"""Impact: fixed signal + growing noise degrades kNN and clustering; DBSCAN first."""

from __future__ import annotations

import numpy as np

from src.impact.clustering_decay import clustering_decay_sweep
from src.impact.density_decay import density_decay_sweep
from src.impact.knn_decay import knn_decay_sweep

NOISE = [0, 15, 95, 495]


def test_knn_accuracy_decays_toward_chance() -> None:
    df = knn_decay_sweep(NOISE, n_samples=500, seed=42)
    acc = df["accuracy"].to_numpy()
    chance = float(df["chance"].iloc[0])
    assert acc[0] > 0.8  # strong when only signal is present
    assert acc[-1] < acc[0]  # degrades as noise is added
    assert acc[-1] > chance  # some signal still survives
    assert acc[0] - acc[-1] > 0.1  # the drop is meaningful


def test_dbscan_collapses_first_and_hardest() -> None:
    df = clustering_decay_sweep(NOISE, n_samples=500, seed=42)
    kmeans = df["kmeans_ari"].to_numpy()
    dbscan = df["dbscan_ari"].to_numpy()
    assert dbscan[0] > 0.8  # strong DBSCAN baseline in low dimension
    assert dbscan[-1] < 0.1  # collapses to ~0 (the Wine 0.00 mechanism)
    # DBSCAN degrades harder than k-means and is the worst at high dimension.
    assert (kmeans[0] - kmeans[-1]) < (dbscan[0] - dbscan[-1])
    assert dbscan[-1] < kmeans[-1]


def test_kde_error_grows_with_dimension() -> None:
    df = density_decay_sweep([2, 5, 20, 50], n_samples=400, seed=42)
    excess = df["excess_nll"].to_numpy()
    assert excess[-1] > excess[0]  # density estimation gets worse with dimension
    assert np.all(np.diff(excess) > 0)  # monotonically worse
