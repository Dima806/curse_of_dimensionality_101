"""kNN accuracy decays as noise dimensions are added to a fixed signal.

The signal never changes; we only pad it with pure-noise features. Accuracy
falls toward chance because the geometry buries the signal: in high dimensions
the "nearest" neighbours are barely nearer than random ones, so a neighbour vote
becomes a coin flip.
"""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

from src.datasets.synthetic import make_signal_noise_classification


def knn_accuracy_at_dimension(
    n_noise_features: int,
    n_samples: int = 800,
    n_signal_features: int = 5,
    n_classes: int = 3,
    class_sep: float = 2.0,
    knn_k: int = 5,
    test_size: float = 0.3,
    seed: int = 42,
) -> float:
    """Test-set accuracy of kNN on fixed signal + ``n_noise_features`` noise dims."""
    x, y = make_signal_noise_classification(
        n_samples=n_samples,
        n_signal_features=n_signal_features,
        n_noise_features=n_noise_features,
        n_classes=n_classes,
        class_sep=class_sep,
        seed=seed,
    )
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=test_size, random_state=seed, stratify=y
    )
    clf = KNeighborsClassifier(n_neighbors=knn_k)
    clf.fit(x_train, y_train)
    return float(clf.score(x_test, y_test))


def knn_decay_sweep(
    noise_dims: list[int],
    n_samples: int = 800,
    n_signal_features: int = 5,
    n_classes: int = 3,
    class_sep: float = 2.0,
    knn_k: int = 5,
    test_size: float = 0.3,
    seed: int = 42,
) -> pd.DataFrame:
    """kNN accuracy vs total dimension as noise is added.

    Returns columns ``total_dim``, ``n_noise_features``, ``accuracy``, ``chance``.
    ``chance`` is the balanced-guess baseline ``1 / n_classes``.
    """
    chance = 1.0 / n_classes
    rows = []
    for n_noise in noise_dims:
        acc = knn_accuracy_at_dimension(
            n_noise_features=n_noise,
            n_samples=n_samples,
            n_signal_features=n_signal_features,
            n_classes=n_classes,
            class_sep=class_sep,
            knn_k=knn_k,
            test_size=test_size,
            seed=seed,
        )
        rows.append(
            {
                "total_dim": n_signal_features + n_noise,
                "n_noise_features": n_noise,
                "accuracy": acc,
                "chance": chance,
            }
        )
    return pd.DataFrame(rows)
