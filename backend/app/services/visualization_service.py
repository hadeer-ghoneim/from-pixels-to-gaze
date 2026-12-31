"""PNG rendering helpers for research FeatureMap objects."""
from __future__ import annotations

from pathlib import Path
import numpy as np


def _shrink(preview: np.ndarray, max_width: int = 900) -> np.ndarray:
    """Subsample display previews only; analysis arrays stay full resolution."""
    step = max(1, -(-preview.shape[1] // max_width))
    return preview[::step, ::step]


def save_feature_preview(feature_map, destination: Path, *, cmap: str = "magma", signed: bool = False) -> None:
    """Render a FeatureMap using robust limits while preserving signed responses."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    values = np.asarray(feature_map.to_full_resolution(), dtype=np.float32)
    values = np.squeeze(values)
    if values.ndim != 2:
        raise ValueError(f"Expected a 2-D feature map, got {values.shape}")
    finite = np.isfinite(values)
    preview = np.zeros(values.shape, dtype=np.float32)
    if finite.any():
        if signed:
            limit = float(np.nanpercentile(np.abs(values[finite]), 99))
            limit = max(limit, 1e-8)
            preview[finite] = np.clip(values[finite] / limit, -1.0, 1.0)
            vmin, vmax = -1.0, 1.0
        else:
            low, high = np.nanpercentile(values[finite], [1, 99])
            if high > low:
                preview[finite] = np.clip((values[finite] - low) / (high - low), 0.0, 1.0)
            vmin, vmax = 0.0, 1.0
    else:
        vmin, vmax = (-1.0, 1.0) if signed else (0.0, 1.0)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    plt.imsave(destination, _shrink(preview), cmap=cmap, vmin=vmin, vmax=vmax)


def save_array_preview(values: np.ndarray, destination: Path, *, cmap: str = "gray", signed: bool = False) -> None:
    """Render a 2-D image/channel array with the same robust scaling policy."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    arr = np.asarray(values, dtype=np.float32)
    finite = np.isfinite(arr)
    preview = np.zeros(arr.shape, dtype=np.float32)
    if finite.any():
        if signed:
            limit = max(float(np.nanpercentile(np.abs(arr[finite]), 99)), 1e-8)
            preview[finite] = np.clip(arr[finite] / limit, -1.0, 1.0)
            bounds = (-1.0, 1.0)
        else:
            low, high = np.nanpercentile(arr[finite], [1, 99])
            if high > low:
                preview[finite] = np.clip((arr[finite] - low) / (high - low), 0.0, 1.0)
            bounds = (0.0, 1.0)
    else:
        bounds = (-1.0, 1.0) if signed else (0.0, 1.0)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    plt.imsave(destination, _shrink(preview), cmap=cmap, vmin=bounds[0], vmax=bounds[1])
