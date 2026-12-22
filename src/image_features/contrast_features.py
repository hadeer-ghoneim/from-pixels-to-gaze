"""Local contrast: Gaussian-weighted local standard deviation of luminance.

contrast(x, y) = sqrt(G*(L^2) - (G*L)^2), with G a normalized Gaussian of the
given sigma (pixels). Values are in luminance units ([0, 0.5] at most).
Boundaries follow the configured padding mode.
"""
from __future__ import annotations

import numpy as np

from .feature_config import ContrastConfig
from .image_preprocessing import block_mean, gaussian_filter


def local_std(lum: np.ndarray, sigma: float, boundary: str = "reflect") -> np.ndarray:
    """Local standard deviation map (H, W), float32, never negative.

    The global mean is subtracted first and float64 is used to limit
    cancellation error; constant images give exactly zero.
    """
    lum = np.asarray(lum, dtype=np.float64)
    centered = lum - lum.mean()
    mean = gaussian_filter(centered, sigma, boundary)
    mean_sq = gaussian_filter(centered * centered, sigma, boundary)
    return np.sqrt(np.maximum(mean_sq - mean * mean, 0.0)).astype(np.float32)


def extract_contrast_features(
    lum: np.ndarray, config: ContrastConfig, boundary: str = "reflect"
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Return (maps, scalars) with maps shaped (n_sigmas, H', W')."""
    full = np.stack([local_std(lum, s, boundary) for s in config.sigmas])
    scalars = {
        "global_mean_contrast": full.reshape(full.shape[0], -1).mean(axis=1, dtype=np.float64),
        "sigmas": np.asarray(config.sigmas, dtype=np.float64),
    }
    return {"local_contrast": block_mean(full, config.stride)}, scalars
