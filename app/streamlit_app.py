"""Streamlit app: feel the curse of dimensionality by moving a slider.

Four interactive demos backed entirely by the ``src`` library:
1. Concentration dial    - near/far ratio climbing to 1.0 with dimension.
2. Volume visualiser     - sphere-in-cube shrinking; Gaussian mass in a shell.
3. Method breaker        - kNN / k-means / DBSCAN degrading as noise is added.
4. Intrinsic-dim checker - upload a matrix, get its intrinsic dim + near/far ratio.

Run with:  make run   (uv run streamlit run app/streamlit_app.py)
"""

from __future__ import annotations

import io

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.escape.intrinsic_dim import estimate_intrinsic_dim
from src.geometry.angles import mean_pairwise_angle
from src.geometry.concentration import concentration_sweep, near_far_ratio_matrix
from src.geometry.volume import gaussian_shell_radii, sphere_in_cube_ratio, volume_sweep
from src.impact.clustering_decay import clustering_decay_sweep
from src.impact.knn_decay import knn_decay_sweep

SEED = 42
DIM_LADDER = [2, 3, 5, 10, 20, 50, 100, 200, 500, 1000]
NOISE_LADDER = [0, 5, 15, 45, 95, 195, 495]

st.set_page_config(page_title="Curse of Dimensionality 101", page_icon="🎯", layout="wide")


@st.cache_data
def _concentration() -> pd.DataFrame:
    return concentration_sweep(DIM_LADDER, 400, 150, np.random.default_rng(SEED))


@st.cache_data
def _volume() -> pd.DataFrame:
    return volume_sweep(DIM_LADDER, 40_000, np.random.default_rng(SEED))


@st.cache_data
def _knn() -> pd.DataFrame:
    return knn_decay_sweep(NOISE_LADDER, n_samples=600, seed=SEED)


@st.cache_data
def _clustering() -> pd.DataFrame:
    return clustering_decay_sweep(NOISE_LADDER, n_samples=600, seed=SEED)


def concentration_tab() -> None:
    st.header("The concentration dial")
    st.write(
        "Slide the dimension and watch the nearest neighbour become as far as the "
        "farthest. When the ratio reaches 1.0, 'nearest' means nothing."
    )
    dim = st.select_slider("Dimension", options=DIM_LADDER, value=1000)
    rng = np.random.default_rng(SEED)
    df = _concentration()
    ratio = float(df.loc[df["dim"] == dim, "near_far_ratio"].iloc[0])
    angle = mean_pairwise_angle(dim, 300, rng)

    col1, col2 = st.columns(2)
    col1.metric(
        "near / far distance ratio", f"{ratio:.3f}", help="1.0 = nearest is as far as farthest"
    )
    col2.metric("mean angle between random vectors", f"{angle:.1f}°")

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df["dim"], y=df["near_far_ratio"], mode="lines+markers", name="near/far ratio"
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[dim],
            y=[ratio],
            mode="markers",
            marker={"size": 16, "color": "red"},
            name="you are here",
        )
    )
    fig.update_layout(
        xaxis_type="log",
        xaxis_title="dimension",
        yaxis_title="near / far ratio",
        yaxis_range=[0, 1.05],
    )
    st.plotly_chart(fig, use_container_width=True)


def volume_tab() -> None:
    st.header("Volume visualiser")
    st.write(
        "A high-dimensional cube keeps almost all its volume in the corners, and a "
        "Gaussian keeps almost all its mass in a thin shell far from the centre."
    )
    dim = st.select_slider("Dimension", options=DIM_LADDER, value=20, key="vol_dim")
    ratio = sphere_in_cube_ratio(dim)
    st.metric("inscribed sphere / cube volume", f"{ratio:.2%}" if ratio > 1e-4 else f"{ratio:.2e}")

    df = _volume()
    col1, col2 = st.columns(2)
    with col1:
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(x=df["dim"], y=df["closed_form"], mode="lines+markers", name="closed form")
        )
        fig.add_trace(
            go.Scatter(x=df["dim"], y=df["monte_carlo"], mode="markers", name="Monte Carlo")
        )
        fig.update_layout(
            title="Sphere-in-cube volume",
            xaxis_type="log",
            xaxis_title="dimension",
            yaxis_title="ratio",
        )
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        radii = gaussian_shell_radii(dim, 4_000, np.random.default_rng(SEED))
        fig = go.Figure()
        fig.add_trace(go.Histogram(x=radii, nbinsx=50, name="distance from origin"))
        fig.add_vline(x=float(np.sqrt(dim)), line_color="red", annotation_text="√dim")
        fig.update_layout(
            title=f"Gaussian shell (dim={dim})",
            xaxis_title="distance from origin",
            yaxis_title="count",
        )
        st.plotly_chart(fig, use_container_width=True)


def method_tab() -> None:
    st.header("The method breaker")
    st.write(
        "Hold the signal fixed and pad it with noise dimensions. Every distance-based "
        "method degrades; DBSCAN collapses first and hardest."
    )
    method = st.radio("Method", ["kNN", "k-means", "DBSCAN"], horizontal=True)
    n_noise = st.select_slider("Noise dimensions added", options=NOISE_LADDER, value=95)

    if method == "kNN":
        df = _knn().rename(columns={"accuracy": "score"})
        baseline = f"accuracy (chance = {df['chance'].iloc[0]:.2f})"
    else:
        col = "kmeans_ari" if method == "k-means" else "dbscan_ari"
        df = _clustering().rename(columns={col: "score"})
        baseline = "adjusted Rand index"

    score = float(df.loc[df["n_noise_features"] == n_noise, "score"].iloc[0])
    st.metric(f"{method} {baseline}", f"{score:.3f}")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["total_dim"], y=df["score"], mode="lines+markers", name=method))
    fig.add_trace(
        go.Scatter(
            x=[df.loc[df["n_noise_features"] == n_noise, "total_dim"].iloc[0]],
            y=[score],
            mode="markers",
            marker={"size": 16, "color": "red"},
            name="you are here",
        )
    )
    fig.update_layout(
        xaxis_type="log", xaxis_title="total dimension (signal + noise)", yaxis_title="score"
    )
    st.plotly_chart(fig, use_container_width=True)


def checker_tab() -> None:
    st.header("Are my distances meaningful?")
    st.write(
        "Upload a numeric CSV (rows = samples, columns = features). You get the "
        "estimated intrinsic dimension and the near/far ratio — the one-number test "
        "of whether distance still carries information on your data."
    )
    uploaded = st.file_uploader("Feature matrix (CSV)", type=["csv"])
    if uploaded is None:
        st.info("No file yet. Using a demo matrix: a 3D signal embedded in 50 dimensions.")
        rng = np.random.default_rng(SEED)
        latent = rng.standard_normal((400, 3))
        x = np.hstack([latent, rng.standard_normal((400, 47)) * 0.01])
    else:
        frame = pd.read_csv(io.BytesIO(uploaded.getvalue()))
        x = frame.select_dtypes("number").to_numpy(dtype=float)

    if x.shape[0] < 10 or x.shape[1] < 2:
        st.error("Need at least 10 rows and 2 numeric columns.")
        return

    est = estimate_intrinsic_dim(x)
    ratio = near_far_ratio_matrix(x, 200, np.random.default_rng(SEED))

    col1, col2, col3 = st.columns(3)
    col1.metric("ambient dimension", int(est["ambient"]))
    col2.metric("intrinsic dimension", f"{est['id_low']:.1f} – {est['id_high']:.1f}")
    col3.metric("near / far ratio", f"{ratio:.3f}")

    if ratio > 0.9:
        st.error("Near/far ratio is very high: Euclidean distance barely separates points here.")
    elif ratio > 0.7:
        st.warning(
            "Near/far ratio is elevated: distances are getting mushy. Consider reducing dimensions."
        )
    else:
        st.success("Near/far ratio is healthy: distances still carry contrast.")


def main() -> None:
    st.title("🎯 The Curse of Dimensionality 101")
    st.caption("Why your nearest neighbour is not actually near.")
    tabs = st.tabs(["Concentration dial", "Volume", "Method breaker", "Intrinsic-dim checker"])
    with tabs[0]:
        concentration_tab()
    with tabs[1]:
        volume_tab()
    with tabs[2]:
        method_tab()
    with tabs[3]:
        checker_tab()


if __name__ == "__main__":
    main()
