"""Evidence for choosing Gabor settings. Changes no extraction parameter.

Uses images only (no gaze data), so the choice cannot be tuned to the outcome.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from .feature_config import GaborConfig
from .feature_diagnostics import (
    block_periodicity, kernel_orientation_tuning, sampling_error_by_stride, uniform_points,
)
from .gabor_features import GaborBank, make_gabor_kernel

CANDIDATES: dict[str, GaborConfig] = {
    "current_8ori_g0.5": GaborConfig(),
    "12ori_g0.5": replace(GaborConfig(), n_orientations=12),
    "8ori_g0.8": replace(GaborConfig(), aspect_ratio=0.8),
}


def coverage_table(candidates: dict[str, GaborConfig] = CANDIDATES) -> pd.DataFrame:
    """Kernel response halfway between, and one step away from, the preferred angle."""
    rows = []
    for name, config in candidates.items():
        spacing = 180.0 / config.n_orientations
        for wavelength in config.wavelengths_px:
            kernel = make_gabor_kernel(wavelength, 0.0, config)
            peak, middle, neighbor = kernel_orientation_tuning(
                kernel, wavelength, np.array([0.0, spacing / 2, spacing]))
            rows.append({
                "candidate": name, "wavelength_px": wavelength,
                "midpoint_ratio": middle / peak, "neighbor_ratio": neighbor / peak,
                "n_filters": config.n_orientations * len(config.wavelengths_px),
                "kernel_size": kernel.shape[0],
            })
    return pd.DataFrame(rows)


def image_evidence(
    lum: np.ndarray, config: GaborConfig, boundary: str = "reflect",
    strides: tuple[int, ...] = (1, 2, 4, 8), n_points: int = 5000, seed: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stride error and grid periodicity for one image, one wavelength at a time."""
    height, width = lum.shape
    x, y = uniform_points(width, height, n_points, seed)
    errors, periodic = [], []
    for wavelength in config.wavelengths_px:
        bank = GaborBank(replace(config, wavelengths_px=(wavelength,)), boundary,
                         cache_kernel_ffts=False)
        energy = bank.energy_maps(lum, stride=1)[0][:, 0]
        table = sampling_error_by_stride({"filter": energy}, strides, x, y)
        errors.append(table.assign(wavelength_px=wavelength))
        for theta, amplitude in zip(bank.thetas_deg, energy):
            periodic.append({
                "wavelength_px": wavelength, "theta_deg": theta,
                "axis_aligned": bool(np.isclose(theta % 90.0, 0.0)),
                "periodicity_8px": block_periodicity(amplitude, 8),
                "periodicity_7px_control": block_periodicity(amplitude, 7),
            })
    return pd.concat(errors, ignore_index=True), pd.DataFrame(periodic)


def storage_table(
    config: GaborConfig, stride_plans: dict[str, tuple[int, ...]],
    width: int = 1680, height: int = 1050, n_images: int = 4317,
) -> pd.DataFrame:
    """Uncompressed float16 storage; each plan gives one stride per wavelength."""
    rows = []
    for name, strides in stride_plans.items():
        if len(strides) != len(config.wavelengths_px):
            raise ValueError(f"Plan {name!r} needs one stride per wavelength")
        cells = sum(int(np.ceil(height / s)) * int(np.ceil(width / s)) for s in strides)
        size = cells * config.n_orientations * 2
        rows.append({"plan": name, "n_orientations": config.n_orientations,
                     "mb_per_image": size / 1e6, "gb_total": size * n_images / 1e9})
    return pd.DataFrame(rows)
