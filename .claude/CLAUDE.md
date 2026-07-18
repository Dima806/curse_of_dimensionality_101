# Project: curse_of_dimensionality_101

## Identity
Educational "101" portfolio project. Teaches the curse of dimensionality from
scratch in pure-Python-on-CPU. Deliverables: **6 Jupyter notebooks**, a **`src/`
library**, a **Streamlit app**. Part of the Dima806 "101"/"arena" family
(shares uv/Makefile/ruff/ty/pytest tooling).

**Thesis (one breath):** in 1,000 dims the nearest point to a query is barely
closer than the farthest (near/far ratio → 1); a 20-dim cube is almost all
corners (sphere-in-cube volume → 0); a high-dim Gaussian's mass lives in a thin
shell at radius ≈ √d, not the center; random high-dim vectors are near-orthogonal.
These geometric facts explain why kNN, k-means, DBSCAN, and distance-based
anomaly detection quietly degrade as features are added — and specifically why
DBSCAN scored **0.00** on 13-dim Wine data in `clustering_arena`.

**Narrative arc (notebooks in order):** distance concentration → volume/shell/
orthogonality → where methods break → the data you need → escaping the curse →
practical checklist.

## Stack & hard constraints
- Python **3.11+** (Codespace runs 3.12). Package manager **`uv` only — never
  `pip`**, never `conda`.
- **No GPU.** Target = **2-CPU / 8 GB GitHub Codespace**. Peak RAM well under 1 GB.
- Everything is numpy over **modest arrays**; keep sample counts small at high dim.
- Each notebook must run in **< 4 minutes** (all six together run in ~50s).
- Runtime deps: scikit-learn, numpy, scipy, pandas, matplotlib, plotly,
  streamlit, pydantic, pydantic-settings, pyyaml.
- **umap-learn is NOT a core dep** — it's an on-demand dependency-group (`umap`).
  Its `pynndescent → llvmlite` chain fails to build on Python 3.12, so it is
  isolated so `uv sync --all-extras` (and `make ci`) never touch it. Install with
  `uv sync --all-extras --group umap`. PCA carries the core reduction story.
- Dev deps: pytest, ruff, ty, jupyter, ipykernel, nbconvert, nbclient.
- Packaging: hatchling with `packages = ["src"]`, so the project installs and
  `from src.x import y` resolves everywhere (tests, notebooks, app) regardless of
  CWD. `[build-system]` is required or `uv sync` errors on the `[project]` table.
- Config via `config/settings.yaml` (dimension ranges, sample sizes, seeds),
  loaded through pydantic-settings in `src/config.py` (repo-root-anchored path,
  `COD_` env overrides).

## Repo structure & module responsibilities
```
src/
  config.py                  # pydantic-settings; load_settings() / get_rng()
  artifacts.py               # save_figure() -> outputs/figures/*.png ; save_json() -> outputs/data/*.json
  visualisation.py           # matplotlib plot_* helpers (return Figure, never plt.show)
  geometry/
    concentration.py         # near_far_ratio, relative_contrast, concentration_sweep, near_far_ratio_matrix
    volume.py                # sphere_in_cube_ratio (closed form) + _monte_carlo; gaussian_shell_*
    angles.py                # pairwise_angles / mean_pairwise_angle / angle_sweep -> 90°
  impact/
    knn_decay.py             # knn_accuracy_at_dimension / knn_decay_sweep
    clustering_decay.py      # baseline_eps (fixed low-dim eps) + clustering_decay_sweep (k-means & DBSCAN ARI)
    density_decay.py         # kde_error_at_dimension (excess NLL over true model) / density_decay_sweep
  escape/
    reduction.py             # pca_reduce / pca_explained_variance ; umap_reduce (lazy importlib, optional)
    metrics.py               # metric_near_far_ratio (euclidean/cosine/fractional) / compare_metrics_sweep
    intrinsic_dim.py         # mle_intrinsic_dim + twonn_intrinsic_dim ; estimate_intrinsic_dim -> RANGE
  datasets/
    synthetic.py             # make_signal_noise_{classification,clusters}: signal in KNOWN subspace + noise
  evaluation/
    comparison.py            # sampling_requirement / method_decay_comparison / tree_vs_distance_decay
notebooks/  01..06 (see arc above) — thin narratives over tested src/ calls
app/streamlit_app.py         # 4 tabs: concentration dial, volume, method-breaker, intrinsic-dim checker
tests/  test_concentration / test_volume / test_angles / test_impact / test_escape   (17 tests)
config/settings.yaml
outputs/figures/*.png (11)   outputs/data/*.json (24)   # produced by running the notebooks
```

## Key numbers (measured; tests & notebooks assert against these — don't drift)
- **Near/far ratio** = mean over queries of (nearest dist / farthest dist).
  ~**0.03** at d=2; ~**0.90** at d=1000; crosses **0.95 by ~d=5000** for uniform
  data. (PRD §8 says ">0.95 at 1000" — optimistic for uniform data; honest value
  is ~0.90. The qualitative claim "nearest barely closer than farthest" holds.)
- **Relative contrast** = (farthest − nearest) / nearest; collapses ~**55 → ~0.1**
  from d=2 to d=1000.
- **near_far_ratio_matrix(X)** — the checklist diagnostic on any matrix. Measured:
  digits(64d)=**0.25**, 3D-signal-in-500d=**0.09**, pure-noise-500d=**0.85**.
- **Sphere-in-cube ratio**: **0.785** (2D), **0.524** (3D), **0.0025** (10D),
  **2.5e-8** (20D). Monte Carlo matches closed form within sampling error at {2,3,10,20}.
- **Gaussian shell:** mean radius ≈ **√d**; relative width shrinks (~0.23 at d=10,
  ~0.03 at d=500).
- **Random-vector angles:** mean → **90°** at every d; the *spread* collapses
  (std ~52° at d=2 → ~2.5° at d=500).
- **Impact (fixed 5-dim signal + noise):** kNN acc **0.95 → 0.66**; DBSCAN ARI
  **0.91 → 0.00** (collapses first & hardest → the Wine 0.00 mechanism); k-means
  ARI stays **~1.0** (see immunity note). Random forest stays **~0.83** where kNN falls.
- **Intrinsic dim** of digits: ambient 64, estimated **~8.8** (MLE and TwoNN agree).

## Core concepts (the "why", for grounding explanations)
- Distance concentration: distances to all points converge → "nearest" ≈ random neighbor.
- Volume flees to corners (sphere/cube → 0) and to the shell (Gaussian mass off-center).
- Near-orthogonality: 3D dot-product intuition misleads in high dim.
- Adding noise features **hurts** distance methods: geometry degrades faster than
  information accumulates. "More features" ≠ "more data".
- **k-means immunity (real theorem, not a bug):** zero-mean isotropic noise
  contributes almost equally to every centroid distance, so it nearly cancels in
  the nearest-centroid argmin. k-means with known `k` resists noise; DBSCAN's
  radius does not. The demo shows this honestly — DBSCAN is the fragile one.
- The escape: real data has low **intrinsic** dimension (lives on a low-dim
  manifold). Find it (PCA/UMAP) or use distance-free methods (tree ensembles
  split rather than measure distance, so they're largely immune).

## Datasets
Purely **synthetic, generated on the fly** — the whole point is to control the
dimension exactly. `datasets/synthetic.py` puts true signal in a **known**
low-dim subspace and pads with pure noise, so performance collapses while we
*know* no information was removed. Signal is seeded independently of noise count,
so it's **identical across noise levels**. `sklearn` digits appear **only in
notebooks 05/06** to estimate intrinsic dimension on real data.

## Coding conventions
- **Seed everything.** Every generator takes an explicit seed / `rng` (default
  from `settings.yaml`). Results must be reproducible run-to-run.
- Pure numpy for the geometry; prefer vectorized ops over Python loops (2-CPU box).
- Library-first: notebooks import from `src/`, they do **not** re-implement math
  inline. Notebook cells read as a narrative that calls tested library code.
- Type-hint public functions (numpy: `numpy.typing.NDArray[np.float64]`);
  `ty check src/` must pass. ty only checks `src/`; app/notebooks need only ruff.
- ruff: line-length 99, `select = E,F,W,I,UP,N,B,A,SIM,PTH`, `ignore = E501`.
  Use `pathlib` (PTH), f-strings (no %-format, UP031).
- **Notebook artifacts convention:** every visual → `save_figure(fig, "NN_name")`
  (PNG in `outputs/figures/`); every table/number/takeaway → `save_json(obj, "NN_name")`
  (JSON in `outputs/data/`). Each notebook also writes an `NN_summary.json` with
  `title`, `metrics`, `takeaways`.

## Testing strategy
Assert against **closed forms and limits**, not golden numbers:
- concentration: ratio → 1 as dim grows (>0.95 at d=5000); contrast collapses.
- volume: Monte Carlo sphere-in-cube matches the closed form at {2,3,10,20}.
- angles: mean ≈ 90° all dims; std strictly decreasing → near-orthogonal.
- impact: kNN decays toward chance; DBSCAN collapses first & hardest; KDE excess NLL rises.
- escape: intrinsic dim ≪ ambient; PCA recovers subspace; cosine < euclidean ratio.
Keep test dims/sample sizes small so the suite stays fast (~2s on 2 CPUs).

## Makefile workflow (use these, not raw commands)
```
make setup      # first-time: install uv, uv sync --all-extras, register kernel
make lint       # ruff format + ruff check --fix + ty check src/   (0 errors)
make test       # pytest                     (17 tests, ~2s)
make notebooks  # execute all notebooks in place (nbconvert, 240s timeout each)
make run        # streamlit app on :8501
make lab        # JupyterLab on :8888
make ci         # sync + lint + test         (the gate; does NOT run notebooks)
make dev        # lint + test (fast loop)
```
Definition of done for any change: `make ci` green; if a notebook or `src/`
module it touches changed, `make notebooks` still runs clean.

## Gotchas & risks
- **umap-learn** won't build on Python 3.12 (llvmlite). Resolved by isolating it
  in the `umap` dependency-group (not installed by `--all-extras`). `umap_reduce`
  lazy-imports via `importlib` and raises a clean install hint if absent, so
  `ty`/CI never need it. PCA independently carries the reduction story.
- Distance concentration is **distribution-dependent**: shown on uniform AND
  Gaussian; structured/low-intrinsic-dim data concentrates differently — that
  caveat *is* the escape hatch, not a bug.
- Intrinsic-dim estimators are **noisy**: use ≥2 estimators, report a **range**
  (`id_low`/`id_high`); the robust claim is qualitative ("far below ambient").
- Cross-link, don't duplicate, `clustering_arena`: the arena *reported* DBSCAN's
  0.00; this project *explains* the geometry that caused it.
- Two PRD numbers were corrected to the true math: near/far ~0.90 (not >0.95) at
  d=1000; sphere-in-cube ~0.0025 (not 0.04) at 10D.

## Token rules
- **Caveman mode: ON** (see `.claude/skills/caveman`). Terse, code-first,
  no tool-call narration, no decorative tables/emoji, exact technical terms.
- Auto-drop caveman for security warnings, irreversible-action confirms, and any
  multi-step sequence where terseness risks misreading.
- Prefer `/compact` at notebook boundaries to keep context lean.
