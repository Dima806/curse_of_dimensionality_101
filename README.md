# The Curse of Dimensionality 101
### Why your nearest neighbour is not actually near

A hands-on, from-scratch introduction to the single most under-appreciated fact
in machine learning: **distance stops meaning anything as dimensions grow.** Pure
Python, CPU-only, runnable end-to-end inside a 2-CPU / 8 GB GitHub Codespace.

Generate random points in a cube and, for a query point, measure the ratio of the
**nearest** neighbour's distance to the **farthest**. In 2 dimensions the nearest
point is dramatically closer — the ratio is ~0.03. Crank the dimension to 1,000
and the ratio climbs to ~0.90, heading for 1.0: the closest point in your entire
dataset is barely closer than the most distant one. *Nearest* and *farthest* have
collapsed into the same thing.

![Distance concentration](outputs/figures/01_distance_concentration.png)

This one geometric fact quietly explains why your kNN degraded, your clustering
fell apart, and your anomaly detector stopped working the moment someone added
more features — including why DBSCAN scored exactly **0.00** on 13-dimensional
Wine data in [clustering_arena](https://github.com/Dima806/clustering_arena).

---

## What it breaks

kNN · k-means · DBSCAN · distance-based anomaly detection · kernel density
estimation · similarity search — everything that assumes *small distance = alike*.

## Quickstart

```bash
make setup       # install uv, sync deps, register the Jupyter kernel
make test        # 17 tests, ~2s
make notebooks   # execute all 6 notebooks (~50s total)
make run         # launch the Streamlit app on :8501
make ci          # the gate: sync + lint (ruff + ty) + test
```

## The one-number diagnostic

Before trusting any distance-based method, run this on your own feature matrix.
A value near 1.0 means Euclidean distance carries almost no contrast on your data.

```python
import numpy as np
from src.geometry.concentration import near_far_ratio_matrix

ratio = near_far_ratio_matrix(X)   # X: (n_samples, n_features)
print(ratio)   # ~0.25 real digits · ~0.09 low-intrinsic-dim signal · ~0.85 pure 500-d noise
```

## The notebooks

| # | Notebook | What it shows |
|---|----------|---------------|
| 01 | [Distance Concentration](notebooks/01_distance_concentration.ipynb) | The near/far ratio climbing from 0.03 to ~0.90; distances literally pile up |
| 02 | [Volume in High Dimensions](notebooks/02_volume_in_high_dimensions.ipynb) | Cubes are all corners; Gaussian mass flees to a √d shell; random vectors go orthogonal |
| 03 | [Where Methods Break](notebooks/03_where_methods_break.ipynb) | Fixed signal + noise → kNN/k-means/DBSCAN decay; DBSCAN dies first (the Wine 0.00 mechanism) |
| 04 | [The Data You Need](notebooks/04_the_data_you_need.ipynb) | The exponential sampling blow-up; kernel density estimation degrading with dimension |
| 05 | [Escaping the Curse](notebooks/05_escaping_the_curse.ipynb) | PCA/UMAP reduction; gentler metrics; real digits have intrinsic dim ~9, not 64 |
| 06 | [Practical Checklist](notebooks/06_practical_checklist.ipynb) | The diagnostic; distance-free tree ensembles; what to do before trusting a distance |

Every visual is saved to [`outputs/figures/`](outputs/figures/) (PNG) and every
number/table/takeaway to [`outputs/data/`](outputs/data/) (JSON), so results are
reproduced as files on each run.

## Key results (measured)

| Phenomenon | Result |
|---|---|
| Near/far ratio (uniform data) | 0.03 (d=2) → 0.90 (d=1000) → >0.95 (d≈5000) |
| Sphere-in-cube volume | 0.785 (2D) → 0.0025 (10D) → ~0 (20D), matches closed form |
| Gaussian shell radius | concentrates at √dim |
| Random-vector angles | mean 90°, spread collapses 52° → 2.5° |
| kNN accuracy (fixed signal + noise) | 0.95 → 0.66 (toward chance) |
| DBSCAN ARI | **0.91 → 0.00** (collapses first and hardest) |
| Random forest vs kNN under noise | RF holds ~0.83 where kNN falls |
| Digits intrinsic dimension | ~8.8 (ambient 64) |

## Streamlit app

Four interactive demos ([`app/streamlit_app.py`](app/streamlit_app.py)):
1. **Concentration dial** — slide the dimension, watch the near/far ratio climb.
2. **Volume visualiser** — the sphere-in-cube shrinking and the Gaussian shell.
3. **Method breaker** — add noise dimensions and watch a method degrade.
4. **Intrinsic-dim checker** — upload a matrix, get its intrinsic dim + near/far ratio.

## Repository layout

```
src/geometry/    concentration, volume, angles          (the phenomena, from scratch)
src/impact/      knn_decay, clustering_decay, density_decay   (the "so what")
src/escape/      reduction (PCA/UMAP), metrics, intrinsic_dim  (the rescue)
src/datasets/    synthetic signal-in-subspace + noise generators
src/evaluation/  method-vs-dimension harness
notebooks/       01–06 (thin narratives over the tested library)
app/             streamlit_app.py
tests/           closed-form / limit assertions (17 tests)
```

## Constraints & reproducibility

- **Python 3.11+**, package manager **`uv`** (no pip, no conda), **no GPU**.
- Fits a **2-CPU / 8 GB** Codespace; peak RAM well under 1 GB; each notebook < 4 min.
- Everything is **seeded**; geometry results are asserted against closed forms and
  limits, not golden numbers.
- **UMAP is optional** (its `llvmlite` build chain is fragile on Python 3.12).
  PCA carries the core reduction story. To enable UMAP:
  `uv sync --all-extras --group umap`.

## References

- Beyer et al. (1999), *When Is "Nearest Neighbor" Meaningful?*, ICDT.
- Aggarwal, Hinneburg & Keim (2001), *On the Surprising Behavior of Distance
  Metrics in High Dimensional Space*, ICDT.
- Bellman (1961), *Adaptive Control Processes* (origin of the term).
- Domingos (2012), *A Few Useful Things to Know About Machine Learning*, CACM.
- Levina & Bickel (2004), *Maximum Likelihood Estimation of Intrinsic Dimension*, NeurIPS.

## License

Apache-2.0 — see [LICENSE](LICENSE).
