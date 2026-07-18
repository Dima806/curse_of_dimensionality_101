"""Synthetic data with a *known* low-dimensional signal, padded with pure noise.

The whole point of the project is to control dimension exactly. These generators
put all real structure in the first ``n_signal_features`` columns and append
``n_noise_features`` columns of pure Gaussian noise. Crucially, the signal is
generated from a fixed seed, so it is *identical* regardless of how much noise
is added: when a method degrades, we know for certain no information was removed.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from sklearn.datasets import make_blobs, make_classification

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int_]


def _pad_with_noise(
    signal: FloatArray,
    n_noise_features: int,
    rng: np.random.Generator,
    scale: float = 1.0,
) -> FloatArray:
    """Append ``n_noise_features`` standard-normal columns to the signal matrix."""
    if n_noise_features <= 0:
        return signal
    noise = rng.standard_normal((signal.shape[0], n_noise_features)) * scale
    return np.hstack([signal, noise]).astype(np.float64)


def make_signal_noise_classification(
    n_samples: int = 800,
    n_signal_features: int = 5,
    n_noise_features: int = 0,
    n_classes: int = 3,
    class_sep: float = 2.0,
    seed: int = 42,
) -> tuple[FloatArray, IntArray]:
    """Classification data: fixed informative signal + pure-noise padding.

    The signal (first ``n_signal_features`` columns) depends only on ``seed`` and
    the signal parameters, never on ``n_noise_features`` — hold those fixed and
    the classification problem is byte-for-byte identical as noise grows.
    """
    x_signal, y = make_classification(
        n_samples=n_samples,
        n_features=n_signal_features,
        n_informative=n_signal_features,
        n_redundant=0,
        n_repeated=0,
        n_classes=n_classes,
        class_sep=class_sep,
        random_state=seed,
    )
    x_signal = x_signal.astype(np.float64)
    noise_rng = np.random.default_rng(seed + 1)
    x = _pad_with_noise(x_signal, n_noise_features, noise_rng)
    return x, y.astype(np.int_)


def make_signal_noise_clusters(
    n_samples: int = 800,
    n_signal_features: int = 5,
    n_noise_features: int = 0,
    n_clusters: int = 3,
    separation: float = 4.5,
    cluster_std: float = 1.0,
    seed: int = 42,
) -> tuple[FloatArray, IntArray]:
    """Clustering data: blobs at a controlled separation + pure-noise padding.

    Cluster centres are placed at ``separation`` from the origin along random
    unit directions in the signal subspace, so the signal-to-noise ratio is
    controlled: at ``separation=4.5`` and ``cluster_std=1`` the blobs are cleanly
    separable in the signal dims but drown as noise dimensions accumulate. Both
    the centres and the points depend only on ``seed`` (never ``n_noise_features``),
    so the true clusters are identical across noise levels. Noise columns are
    scaled to ``cluster_std`` to match the within-cluster scatter.
    """
    center_rng = np.random.default_rng(seed * 10 + 7)
    directions = center_rng.standard_normal((n_clusters, n_signal_features))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    centers = directions * separation
    x_signal, y = make_blobs(
        n_samples=n_samples,
        centers=centers,
        cluster_std=cluster_std,
        random_state=seed,
    )
    x_signal = x_signal.astype(np.float64)
    noise_rng = np.random.default_rng(seed + 1)
    x = _pad_with_noise(x_signal, n_noise_features, noise_rng, scale=cluster_std)
    return x, y.astype(np.int_)
