"""Luminance features.

Luminance is float32 in [0, 1] (see `image_preprocessing.to_luminance`).
Local mean luminance is a Gaussian-weighted average (sigma in pixels).
"""
from __future__ import annotations

import numpy as np

from .feature_config import LuminanceConfig
from .image_preprocessing import block_mean, gaussian_filter


def global_luminance_stats(lum: np.ndarray) -> dict[str, float]:
    """Global mean and (population) standard deviation of luminance."""
    lum = np.asarray(lum, dtype=np.float64)
    return {"mean": float(lum.mean()), "std": float(lum.std())}


def local_mean_luminance(
    lum: np.ndarray, sigmas: tuple[float, ...], boundary: str = "reflect"
) -> np.ndarray:
    """Gaussian-weighted local mean, shape (n_sigmas, H, W), float32."""
    lum = np.asarray(lum, dtype=np.float32)
    return np.stack([gaussian_filter(lum, s, boundary) for s in sigmas])


def extract_luminance_features(
    lum: np.ndarray, config: LuminanceConfig, boundary: str = "reflect"
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Return (maps, scalars); maps are block-averaged by config.stride."""
    stats = global_luminance_stats(lum)
    local = local_mean_luminance(lum, config.local_sigmas, boundary)
    maps = {
        "luminance": block_mean(np.asarray(lum, dtype=np.float32), config.stride),
        "local_mean_luminance": block_mean(local, config.stride),
    }
    scalars = {
        "global_mean": np.asarray(stats["mean"]),
        "global_std": np.asarray(stats["std"]),
        "sigmas": np.asarray(config.local_sigmas, dtype=np.float64),
    }
    return maps, scalars
