"""Dimensionality reduction: recover a usable low-dimensional representation.

PCA is the core, zero-friction reducer and carries the story on its own. UMAP is
a bonus (imported lazily so a missing/awkward install never breaks the library
or the type checker); install it with ``uv sync --all-extras --group umap``.
"""

from __future__ import annotations

import importlib

import numpy as np
import numpy.typing as npt
from sklearn.decomposition import PCA

FloatArray = npt.NDArray[np.float64]


def pca_reduce(
    x: FloatArray,
    n_components: int = 2,
    seed: int = 42,
) -> FloatArray:
    """Project ``x`` onto its top ``n_components`` principal components."""
    pca = PCA(n_components=n_components, random_state=seed)
    return pca.fit_transform(x).astype(np.float64)


def pca_explained_variance(x: FloatArray, n_components: int | None = None) -> FloatArray:
    """Cumulative explained-variance ratio, for choosing how many dims to keep."""
    pca = PCA(n_components=n_components)
    pca.fit(x)
    return np.cumsum(pca.explained_variance_ratio_).astype(np.float64)


def umap_reduce(
    x: FloatArray,
    n_components: int = 2,
    n_neighbors: int = 15,
    min_dist: float = 0.1,
    seed: int = 42,
) -> FloatArray:
    """Project ``x`` with UMAP. Requires the optional ``umap`` dependency group.

    Imported dynamically so the rest of the library works without umap-learn.
    """
    try:
        umap_module = importlib.import_module("umap")
    except ImportError as exc:  # pragma: no cover - exercised only without umap
        raise ImportError(
            "umap-learn is not installed. Install it with: uv sync --all-extras --group umap"
        ) from exc
    reducer = umap_module.UMAP(
        n_components=n_components,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        random_state=seed,
    )
    return np.asarray(reducer.fit_transform(x), dtype=np.float64)
