"""Clustering quality (ARI) decays with dimension; DBSCAN dies first.

Both k-means and DBSCAN are run on a fixed set of blobs padded with growing
noise. The DBSCAN radius ``eps`` is tuned once, at the low-dimensional baseline,
and then held fixed across the sweep -- exactly what a practitioner does. As
noise dimensions accumulate all pairwise distances concentrate, that radius
stops meaning anything, and DBSCAN collapses from a strong baseline to ~0 ARI
the instant noise is added.

k-means with the true ``k`` is comparatively robust to zero-mean isotropic
noise: the noise contributes almost equally to the distance from a point to
every centroid, so it nearly cancels in the nearest-centroid assignment. That
asymmetry -- DBSCAN's radius fails, k-means's centroids largely survive -- is the
mechanism behind DBSCAN's 0.00 ARI on 13-dimensional Wine data in clustering_arena.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.neighbors import NearestNeighbors

from src.datasets.synthetic import make_signal_noise_clusters


def baseline_eps(
    n_samples: int = 800,
    n_signal_features: int = 5,
    n_clusters: int = 3,
    separation: float = 4.5,
    cluster_std: float = 1.0,
    min_samples: int = 5,
    eps_factor: float = 1.3,
    seed: int = 42,
) -> float:
    """DBSCAN radius chosen at the noise-free baseline: median k-NN distance * factor."""
    x, _ = make_signal_noise_clusters(
        n_samples=n_samples,
        n_signal_features=n_signal_features,
        n_noise_features=0,
        n_clusters=n_clusters,
        separation=separation,
        cluster_std=cluster_std,
        seed=seed,
    )
    nn = NearestNeighbors(n_neighbors=min_samples)
    nn.fit(x)
    distances, _ = nn.kneighbors(x)
    return float(np.median(distances[:, -1]) * eps_factor)


def clustering_ari_at_dimension(
    n_noise_features: int,
    eps: float,
    n_samples: int = 800,
    n_signal_features: int = 5,
    n_clusters: int = 3,
    separation: float = 4.5,
    cluster_std: float = 1.0,
    min_samples: int = 5,
    seed: int = 42,
) -> dict[str, float]:
    """ARI of k-means and (fixed-``eps``) DBSCAN on fixed blobs + noise dims."""
    x, y = make_signal_noise_clusters(
        n_samples=n_samples,
        n_signal_features=n_signal_features,
        n_noise_features=n_noise_features,
        n_clusters=n_clusters,
        separation=separation,
        cluster_std=cluster_std,
        seed=seed,
    )

    kmeans = KMeans(n_clusters=n_clusters, n_init=10, random_state=seed)
    kmeans_labels = kmeans.fit_predict(x)

    dbscan = DBSCAN(eps=eps, min_samples=min_samples)
    dbscan_labels = dbscan.fit_predict(x)

    return {
        "kmeans_ari": float(adjusted_rand_score(y, kmeans_labels)),
        "dbscan_ari": float(adjusted_rand_score(y, dbscan_labels)),
    }


def clustering_decay_sweep(
    noise_dims: list[int],
    n_samples: int = 800,
    n_signal_features: int = 5,
    n_clusters: int = 3,
    separation: float = 4.5,
    cluster_std: float = 1.0,
    min_samples: int = 5,
    eps_factor: float = 1.3,
    seed: int = 42,
) -> pd.DataFrame:
    """k-means and DBSCAN ARI vs total dimension, DBSCAN's ``eps`` fixed at baseline.

    Returns columns ``total_dim``, ``n_noise_features``, ``kmeans_ari``,
    ``dbscan_ari``, ``dbscan_eps``.
    """
    eps = baseline_eps(
        n_samples=n_samples,
        n_signal_features=n_signal_features,
        n_clusters=n_clusters,
        separation=separation,
        cluster_std=cluster_std,
        min_samples=min_samples,
        eps_factor=eps_factor,
        seed=seed,
    )
    rows = []
    for n_noise in noise_dims:
        result = clustering_ari_at_dimension(
            n_noise_features=n_noise,
            eps=eps,
            n_samples=n_samples,
            n_signal_features=n_signal_features,
            n_clusters=n_clusters,
            separation=separation,
            cluster_std=cluster_std,
            min_samples=min_samples,
            seed=seed,
        )
        rows.append(
            {
                "total_dim": n_signal_features + n_noise,
                "n_noise_features": n_noise,
                "dbscan_eps": eps,
                **result,
            }
        )
    return pd.DataFrame(rows)
