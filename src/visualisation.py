"""Shared plotting helpers (matplotlib) for the notebooks.

Every function returns a Figure and never calls ``plt.show()`` so the same code
works inline in a notebook and headless in CI. Persist a returned figure with
``src.artifacts.save_figure``.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure


def plot_concentration(df: pd.DataFrame) -> Figure:
    """Near/far ratio and relative contrast vs dimension (from concentration_sweep)."""
    fig, ax1 = plt.subplots(figsize=(7, 4.5))
    ax1.plot(df["dim"], df["near_far_ratio"], "o-", color="#c1272d", label="near/far ratio")
    ax1.set_xscale("log")
    ax1.set_xlabel("dimension")
    ax1.set_ylabel("near / far ratio")
    ax1.set_ylim(0, 1.02)
    ax1.axhline(1.0, ls="--", lw=0.8, color="grey")

    ax2 = ax1.twinx()
    ax2.plot(df["dim"], df["relative_contrast"], "s--", color="#2a6f97", label="relative contrast")
    ax2.set_ylabel("relative contrast")
    ax1.set_title("Distance concentration: nearest becomes as far as farthest")
    fig.tight_layout()
    return fig


def plot_volume(df: pd.DataFrame) -> Figure:
    """Sphere-in-cube ratio (closed form + Monte Carlo) vs dimension."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(df["dim"], df["closed_form"], "o-", color="#c1272d", label="closed form")
    ax.plot(df["dim"], df["monte_carlo"], "x", color="#2a6f97", label="Monte Carlo")
    ax.set_xlabel("dimension")
    ax.set_ylabel("inscribed sphere / cube volume")
    ax.set_title("A high-dimensional cube is all corners")
    ax.legend()
    fig.tight_layout()
    return fig


def plot_angles(df: pd.DataFrame) -> Figure:
    """Mean pairwise angle of random vectors vs dimension, collapsing to 90 degrees."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(df["dim"], df["mean_angle"], "o-", color="#6a4c93")
    ax.fill_between(
        df["dim"],
        df["mean_angle"] - df["std_angle"],
        df["mean_angle"] + df["std_angle"],
        alpha=0.2,
        color="#6a4c93",
    )
    ax.axhline(90, ls="--", lw=0.8, color="grey")
    ax.set_xscale("log")
    ax.set_xlabel("dimension")
    ax.set_ylabel("mean pairwise angle (degrees)")
    ax.set_title("Random high-dimensional vectors are nearly orthogonal")
    fig.tight_layout()
    return fig


def plot_method_decay(df: pd.DataFrame) -> Figure:
    """kNN accuracy and k-means / DBSCAN ARI vs total dimension (fixed signal)."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(df["total_dim"], df["knn_accuracy"], "o-", label="kNN accuracy", color="#c1272d")
    ax.plot(df["total_dim"], df["kmeans_ari"], "s-", label="k-means ARI", color="#2a6f97")
    ax.plot(df["total_dim"], df["dbscan_ari"], "^-", label="DBSCAN ARI", color="#e09f3e")
    ax.set_xscale("log")
    ax.set_xlabel("total dimension (signal + noise)")
    ax.set_ylabel("score")
    ax.set_title("Fixed signal, growing noise: everything decays; DBSCAN first")
    ax.legend()
    fig.tight_layout()
    return fig
