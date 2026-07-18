"""Persistence helpers: save figures as PNG and results as JSON.

Notebooks call ``save_figure`` for every visual (``outputs/figures/*.png``) and
``save_json`` for every textual/numerical result (``outputs/data/*.json``), so a
notebook's outputs are fully reproduced as files on disk on each run.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

_REPO_ROOT = Path(__file__).resolve().parent.parent
FIGURES_DIR = _REPO_ROOT / "outputs" / "figures"
DATA_DIR = _REPO_ROOT / "outputs" / "data"


def save_figure(fig: Figure, name: str) -> Path:
    """Save ``fig`` as a PNG under ``outputs/figures`` and return its path."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / (name if name.endswith(".png") else f"{name}.png")
    fig.savefig(path, dpi=120, bbox_inches="tight")
    return path


def _to_serializable(obj: Any) -> Any:
    """Best-effort conversion of numpy / pandas objects to JSON-friendly types."""
    if isinstance(obj, pd.DataFrame):
        return obj.to_dict(orient="records")
    if isinstance(obj, pd.Series):
        return obj.to_dict()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def save_json(payload: Any, name: str) -> Path:
    """Save ``payload`` (dict, DataFrame, or list) as JSON under ``outputs/data``.

    DataFrames are first converted to records so a notebook's tables round-trip
    to a readable JSON file.
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = DATA_DIR / (name if name.endswith(".json") else f"{name}.json")
    if isinstance(payload, pd.DataFrame):
        payload = payload.to_dict(orient="records")
    path.write_text(json.dumps(payload, indent=2, default=_to_serializable))
    return path
