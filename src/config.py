"""Typed configuration loaded from ``config/settings.yaml``.

The YAML path is resolved relative to the repository root, not the current
working directory, so the same call works from a notebook (CWD = ``notebooks/``),
a test, or the Streamlit app. Values can be overridden by ``COD_``-prefixed
environment variables.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import yaml
from pydantic import BaseModel, Field
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

_REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = _REPO_ROOT / "config" / "settings.yaml"


class ImpactConfig(BaseModel):
    """Parameters for the fixed-signal + growing-noise impact experiments."""

    n_samples: int = 800
    n_signal_features: int = 5
    n_classes: int = 3
    n_clusters: int = 3
    class_sep: float = 2.0
    separation: float = 4.5
    cluster_std: float = 1.0
    eps_factor: float = 1.3
    noise_dims: list[int] = Field(default_factory=lambda: [0, 5, 15, 45, 95, 195, 495])
    knn_k: int = 5
    test_size: float = 0.3


class Settings(BaseSettings):
    """Top-level project configuration."""

    model_config = SettingsConfigDict(
        yaml_file=DEFAULT_CONFIG_PATH,
        env_prefix="COD_",
        extra="ignore",
    )

    seed: int = 42
    dimensions: list[int] = Field(
        default_factory=lambda: [2, 3, 5, 10, 20, 50, 100, 200, 500, 1000]
    )
    n_points: int = 500
    n_queries: int = 200
    n_monte_carlo: int = 50_000
    n_vectors: int = 500
    volume_check_dims: list[int] = Field(default_factory=lambda: [2, 3, 10, 20])
    impact: ImpactConfig = Field(default_factory=ImpactConfig)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        # Precedence: explicit init kwargs > env vars > YAML file.
        return (init_settings, env_settings, YamlConfigSettingsSource(settings_cls))


def load_settings(path: Path | None = None) -> Settings:
    """Return project settings.

    With no argument, load the repo-root ``config/settings.yaml`` (plus any
    ``COD_`` env overrides). With an explicit ``path``, load that YAML file.
    """
    if path is None:
        return Settings()
    data: dict[str, Any] = yaml.safe_load(path.read_text()) or {}
    return Settings(**data)


def get_rng(seed: int | None = None) -> np.random.Generator:
    """Return a seeded numpy random generator (reproducibility everywhere)."""
    if seed is None:
        seed = load_settings().seed
    return np.random.default_rng(seed)
