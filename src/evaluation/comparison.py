"""Method-vs-dimension harness and the exponential sampling requirement.

Ties the impact demonstrations together for the notebooks: one call produces the
combined kNN / k-means / DBSCAN decay table, and one call produces the table of
how many samples a fixed-density grid needs as dimension grows.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

from src.datasets.synthetic import make_signal_noise_classification
from src.impact.clustering_decay import clustering_decay_sweep
from src.impact.knn_decay import knn_decay_sweep


def sampling_requirement(
    dimensions: list[int],
    points_per_axis: int = 10,
) -> pd.DataFrame:
    """Points needed to keep ``points_per_axis`` samples per dimension.

    ``points_needed = points_per_axis ** dim`` — the exponential blow-up. Also
    returns ``log10_points`` because the raw column leaves the axis immediately.
    """
    rows = []
    log_ppa = np.log10(points_per_axis)
    for dim in dimensions:
        rows.append(
            {
                "dim": dim,
                "points_per_axis": points_per_axis,
                "points_needed": float(points_per_axis) ** dim,
                "log10_points": dim * log_ppa,
            }
        )
    return pd.DataFrame(rows)


def method_decay_comparison(
    noise_dims: list[int],
    n_samples: int = 800,
    n_signal_features: int = 5,
    n_classes: int = 3,
    n_clusters: int = 3,
    class_sep: float = 2.0,
    cluster_std: float = 1.0,
    knn_k: int = 5,
    test_size: float = 0.3,
    seed: int = 42,
) -> pd.DataFrame:
    """Combined kNN accuracy and k-means / DBSCAN ARI vs total dimension.

    Returns columns ``total_dim``, ``n_noise_features``, ``knn_accuracy``,
    ``kmeans_ari``, ``dbscan_ari`` — the single table behind notebook 03.
    """
    knn = knn_decay_sweep(
        noise_dims,
        n_samples=n_samples,
        n_signal_features=n_signal_features,
        n_classes=n_classes,
        class_sep=class_sep,
        knn_k=knn_k,
        test_size=test_size,
        seed=seed,
    ).rename(columns={"accuracy": "knn_accuracy"})

    clustering = clustering_decay_sweep(
        noise_dims,
        n_samples=n_samples,
        n_signal_features=n_signal_features,
        n_clusters=n_clusters,
        cluster_std=cluster_std,
        seed=seed,
    )

    merged = knn.merge(
        clustering[["total_dim", "kmeans_ari", "dbscan_ari"]],
        on="total_dim",
        how="inner",
    )
    return merged[
        [
            "total_dim",
            "n_noise_features",
            "knn_accuracy",
            "kmeans_ari",
            "dbscan_ari",
        ]
    ]


def tree_vs_distance_decay(
    noise_dims: list[int],
    n_samples: int = 800,
    n_signal_features: int = 5,
    n_classes: int = 3,
    class_sep: float = 2.0,
    knn_k: int = 5,
    test_size: float = 0.3,
    seed: int = 42,
) -> pd.DataFrame:
    """kNN (distance-based) vs random forest (distance-free) accuracy as noise grows.

    The random forest splits on individual features rather than measuring
    distance, so it is largely immune to noise padding while kNN falls. Returns
    columns ``total_dim``, ``n_noise_features``, ``knn_accuracy``,
    ``rf_accuracy``, ``chance``.
    """
    chance = 1.0 / n_classes
    rows = []
    for n_noise in noise_dims:
        x, y = make_signal_noise_classification(
            n_samples=n_samples,
            n_signal_features=n_signal_features,
            n_noise_features=n_noise,
            n_classes=n_classes,
            class_sep=class_sep,
            seed=seed,
        )
        x_train, x_test, y_train, y_test = train_test_split(
            x, y, test_size=test_size, random_state=seed, stratify=y
        )
        knn = KNeighborsClassifier(n_neighbors=knn_k).fit(x_train, y_train)
        forest = RandomForestClassifier(n_estimators=200, random_state=seed).fit(x_train, y_train)
        rows.append(
            {
                "total_dim": n_signal_features + n_noise,
                "n_noise_features": n_noise,
                "knn_accuracy": float(knn.score(x_test, y_test)),
                "rf_accuracy": float(forest.score(x_test, y_test)),
                "chance": chance,
            }
        )
    return pd.DataFrame(rows)
