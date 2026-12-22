"""Checks of saved feature files: shapes, ranges, finiteness and spatial alignment."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .feature_config import FAMILIES, FeatureConfig
from .feature_maps import (
    FAMILY_ARRAYS, FeatureMap, FeatureStore, family_path, output_is_current,
)
from .gradient_features import gradient_magnitude, sobel_gradients
from .image_preprocessing import block_mean, prepare_luminance

RANGE_TOLERANCE = 2e-3  # float16 rounding headroom


def validate_family_file(
    path: str | Path, family: str, config: FeatureConfig,
    expected_size: tuple[int, int] | None = None,
) -> list[str]:
    """Problems found in one family file (empty list means valid)."""
    ok, reason = output_is_current(path, family, config)
    if not ok:
        return [f"not current: {reason}"]
    problems: list[str] = []
    with np.load(path, allow_pickle=False) as data:
        width, height = int(data["image_width"]), int(data["image_height"])
        if expected_size is not None and (width, height) != tuple(expected_size):
            problems.append(f"stored size {(width, height)} != expected {tuple(expected_size)}")
        stride = int(data["stride"])
        for key in FAMILY_ARRAYS[family]["maps"]:
            try:
                fmap = FeatureMap(key, data[key], width, height, stride)
            except ValueError as exc:
                problems.append(str(exc))
                continue
            values = fmap.data.astype(np.float32)
            if not np.isfinite(values).all():
                problems.append(f"{key}: non-finite values")
                continue
            lo, hi = float(values.min()), float(values.max())
            if key in ("luminance", "local_mean_luminance"):
                if lo < -RANGE_TOLERANCE or hi > 1 + RANGE_TOLERANCE:
                    problems.append(f"{key}: range [{lo:.4f}, {hi:.4f}] outside [0, 1]")
            elif key in ("local_contrast", "grad_magnitude", "gabor_energy") and lo < 0:
                problems.append(f"{key}: negative values (min {lo:.4g})")
        if family == "fft":
            fractions = data["band_power_fraction"]
            if np.isfinite(fractions).all() and abs(float(fractions.sum()) - 1) > 1e-6:
                problems.append("fft band fractions do not sum to 1")
    return problems


def validate_outputs(
    names: list[str], output_dir: str | Path, config: FeatureConfig,
    families: tuple[str, ...] = FAMILIES,
) -> pd.DataFrame:
    """One row per (image, family) with a status and any problems."""
    rows = []
    for name in names:
        for family in families:
            path = family_path(output_dir, family, name)
            problems = validate_family_file(path, family, config, config.preprocessing.expected_size)
            rows.append({
                "image_name": name, "family": family,
                "valid": not problems, "problems": "; ".join(problems),
            })
    return pd.DataFrame(rows)


def alignment_check(
    store: FeatureStore, image_name: str, image_path: str | Path, config: FeatureConfig
) -> dict[str, float]:
    """Compare saved maps with values recomputed from the image.

    Block-grid errors should be at float16 rounding level. The full-resolution
    correlation with the original luminance would drop sharply if a map were
    transposed, flipped or shifted.
    """
    prepared = prepare_luminance(image_path, config.preprocessing)
    maps = store.load_maps(image_name, ("luminance", "gradients"))
    lum_map, mag_map = maps["luminance"], maps["grad_magnitude"]
    if (lum_map.image_width, lum_map.image_height) != (prepared.width, prepared.height):
        raise ValueError("Stored image size differs from the image on disk")

    expected_lum = block_mean(prepared.luminance, lum_map.stride)
    gx, gy = sobel_gradients(prepared.luminance, config.preprocessing.boundary)
    expected_mag = block_mean(gradient_magnitude(gx, gy), mag_map.stride)
    full = lum_map.to_full_resolution()
    corr = np.corrcoef(full.ravel(), prepared.luminance.ravel())[0, 1]
    return {
        "luminance_max_abs_error": float(np.abs(lum_map.data.astype(np.float32) - expected_lum).max()),
        "grad_magnitude_max_abs_error": float(
            np.abs(mag_map.data.astype(np.float32) - expected_mag).max()),
        "luminance_fullres_correlation": float(corr),
    }


def summarize_ranges(store: FeatureStore, image_name: str) -> pd.DataFrame:
    """Shape, stride and value range of every stored and derived map for an image."""
    rows = []
    for name, fmap in store.load_maps(image_name).items():
        values = fmap.data.astype(np.float32)
        rows.append({
            "map": name, "shape": tuple(values.shape), "stride": fmap.stride,
            "image_size": (fmap.image_width, fmap.image_height),
            "min": float(values.min()), "mean": float(values.mean()), "max": float(values.max()),
        })
    return pd.DataFrame(rows)
