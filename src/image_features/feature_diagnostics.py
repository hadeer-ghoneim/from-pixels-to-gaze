"""Scientific diagnostics that inform parameter choices (they change no outputs).

All quantities are measured, not assumed: orientation tuning width, wavelength
stability (including wavelength 4 px), Nyquist leakage of the kernels, JPEG
sensitivity and 8-px block periodicity, and the sampling error introduced by
storing maps at a stride. Sample points for sampling error are drawn uniformly
over the image; no gaze data is used.
"""
from __future__ import annotations

import io
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from .feature_config import FeatureConfig
from .feature_maps import FeatureMap
from .gabor_features import GaborBank, gabor_sigma, make_gabor_kernel
from .gradient_features import gradient_magnitude, sobel_gradients
from .image_loader import load_image
from .image_preprocessing import block_mean, to_luminance
from .contrast_features import local_std


# ------------------------------------------------------------------ helpers
def make_grating(
    theta_deg: float, wavelength: float, size: int = 128, phase: float = 0.0,
    amplitude: float = 0.4,
) -> np.ndarray:
    """Luminance grating; theta is the wave-vector direction (x right, y down)."""
    y, x = np.mgrid[0:size, 0:size].astype(np.float64)
    t = np.deg2rad(theta_deg)
    arg = 2 * np.pi * (x * np.cos(t) + y * np.sin(t)) / wavelength + phase
    return (0.5 + amplitude * np.cos(arg)).astype(np.float32)


def uniform_points(width: int, height: int, n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Uniform random image coordinates in [0, W) x [0, H)."""
    rng = np.random.default_rng(seed)
    return rng.uniform(0, width, n), rng.uniform(0, height, n)


def fwhm_periodic(angles_deg: np.ndarray, values: np.ndarray, period: float = 180.0) -> float:
    """Full width at half maximum of a periodic curve on a uniform grid.

    `values` must be non-negative; crossings use linear interpolation. NaN if
    the curve never falls below half of its maximum.
    """
    v = np.asarray(values, dtype=np.float64)
    n = v.size
    i0 = int(np.argmax(v))
    half = v[i0] / 2.0

    def crossing(direction: int) -> float:
        prev = v[i0]
        for j in range(1, n):
            cur = v[(i0 + direction * j) % n]
            if cur <= half:
                return (j - 1) + (prev - half) / (prev - cur)
            prev = cur
        return float("nan")

    return float((crossing(-1) + crossing(1)) * period / n)


# --------------------------------------------------------- orientation tuning
def kernel_orientation_tuning(
    kernel: np.ndarray, wavelength: float, angles_deg: np.ndarray
) -> np.ndarray:
    """|transfer function| of a kernel on the ring |f| = 1/wavelength vs grating angle.

    A real grating with wave-vector angle phi contains +f and -f. The complex
    kernel responds to the component nearest its preferred direction, so the
    angle is folded into [-90, 90) before evaluating the transfer function.
    """
    angles_deg = ((np.asarray(angles_deg, dtype=np.float64) + 90.0) % 180.0) - 90.0
    radius = kernel.shape[0] // 2
    offsets = np.arange(-radius, radius + 1, dtype=np.float64)
    y, x = np.meshgrid(offsets, offsets, indexing="ij")
    out = np.empty(len(angles_deg))
    for i, angle in enumerate(np.deg2rad(angles_deg)):
        fx, fy = np.cos(angle) / wavelength, np.sin(angle) / wavelength
        out[i] = np.abs((kernel * np.exp(-2j * np.pi * (fx * x + fy * y))).sum())
    return out


def grating_orientation_tuning(
    config: FeatureConfig, wavelength: float, angles_deg: np.ndarray,
    size: int = 128, margin: int = 32,
) -> np.ndarray:
    """Mean interior energy of each orientation channel for gratings of the
    filter's own wavelength; shape (n_angles, n_orientations)."""
    bank = GaborBank(replace(config.gabor, wavelengths_px=(wavelength,)),
                     config.preprocessing.boundary)
    rows = []
    for angle in angles_deg:
        energy, _ = bank.energy_maps(make_grating(angle, wavelength, size), stride=1)
        rows.append(energy[:, 0, margin:-margin, margin:-margin].mean(axis=(1, 2)))
    return np.asarray(rows)


def orientation_tuning_summary(
    config: FeatureConfig, wavelengths: tuple[float, ...] | None = None,
    size: int | None = None, margin: int | None = None,
) -> pd.DataFrame:
    """Measured orientation bandwidth and channel coverage per wavelength.

    size and margin default to values scaled to the kernel (the test image must be
    larger than the kernel, or edge effects broaden the measured tuning).

    fwhm_*: full width at half maximum (amplitude) of the channel tuning curve,
    from the kernel transfer function and from grating responses.
    neighbor_ratio: response of a channel to a grating one channel spacing
    (180 / n) away, relative to its peak. midpoint_ratio: the same at half a
    spacing, i.e. the worst-covered orientation between two channels (measured
    directly, not interpolated). Values near 1 mean even coverage.
    """
    step = config.diagnostics.orientation_step_deg
    angles = np.arange(0.0, 180.0, step)
    spacing = 180.0 / config.gabor.n_orientations
    rows = []
    for wavelength in wavelengths or config.gabor.wavelengths_px:
        kernel = make_gabor_kernel(wavelength, 0.0, config.gabor)
        m = margin if margin is not None else max(32, kernel.shape[0] // 2 + 16)
        n = size if size is not None else 2 * m + 96
        k_curve = kernel_orientation_tuning(kernel, wavelength, angles)
        g_curve = grating_orientation_tuning(config, wavelength, angles, n, m)[:, 0]
        extra = grating_orientation_tuning(
            config, wavelength, np.array([spacing / 2, spacing]), n, m)[:, 0]
        rows.append({
            "wavelength_px": wavelength,
            "sigma_px": gabor_sigma(wavelength, config.gabor.bandwidth_octaves),
            "kernel_size": kernel.shape[0],
            "fwhm_kernel_deg": fwhm_periodic(angles, k_curve),
            "fwhm_grating_deg": fwhm_periodic(angles, g_curve),
            "channel_spacing_deg": spacing,
            "midpoint_ratio": float(extra[0] / g_curve.max()),
            "neighbor_ratio": float(extra[1] / g_curve.max()),
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------- wavelength stability
def frequency_tuning(
    config: FeatureConfig, grating_wavelengths: np.ndarray | None = None,
    size: int = 128, margin: int = 32,
) -> pd.DataFrame:
    """Energy of each wavelength channel (orientation 0) vs grating wavelength."""
    grid = grating_wavelengths if grating_wavelengths is not None else np.geomspace(2.5, 48, 24)
    bank = GaborBank(config.gabor, config.preprocessing.boundary)
    rows = []
    for wavelength in grid:
        energy, _ = bank.energy_maps(make_grating(0.0, wavelength, size), stride=1)
        interior = energy[0, :, margin:-margin, margin:-margin].mean(axis=(1, 2))
        rows.append({"grating_wavelength_px": float(wavelength),
                     **{f"filter_{w:g}px": float(v) for w, v in zip(bank.wavelengths, interior)}})
    return pd.DataFrame(rows)


def phase_invariance(
    config: FeatureConfig, wavelength: float, size: int = 128, margin: int = 32
) -> dict[str, float]:
    """Phase sensitivity of the quadrature energy for a matched grating.

    phase_cv: CV across phases of the interior mean energy.
    spatial_cv: mean over phases of the CV across interior positions.
    """
    bank = GaborBank(replace(config.gabor, wavelengths_px=(wavelength,)),
                     config.preprocessing.boundary)
    means, spatial = [], []
    for phase in np.linspace(0, 2 * np.pi, config.diagnostics.n_phases, endpoint=False):
        energy, _ = bank.energy_maps(make_grating(0.0, wavelength, size, phase), stride=1)
        interior = energy[0, 0, margin:-margin, margin:-margin]
        means.append(interior.mean())
        spatial.append(interior.std() / interior.mean())
    means = np.asarray(means)
    return {"wavelength_px": wavelength, "mean_energy": float(means.mean()),
            "phase_cv": float(means.std() / means.mean()),
            "spatial_cv": float(np.mean(spatial))}


def nyquist_leakage(wavelength: float, theta_deg: float, config: FeatureConfig) -> float:
    """Fraction of the kernel's continuous-spectrum power beyond Nyquist.

    Analytic estimate for the untruncated Gabor: power ~ exp(-4 pi^2 sigma^2 df_par^2
    - 4 pi^2 (sigma/gamma)^2 f_perp^2) centered on the carrier frequency. Power
    outside |fx|, |fy| <= 0.5 would alias when the kernel is sampled on the pixel grid.
    """
    sigma = gabor_sigma(wavelength, config.gabor.bandwidth_octaves)
    gamma = config.gabor.aspect_ratio
    f = np.arange(-2.0, 2.0, 0.005)
    fx, fy = np.meshgrid(f, f, indexing="xy")
    t = np.deg2rad(theta_deg)
    f0 = 1.0 / wavelength
    par = fx * np.cos(t) + fy * np.sin(t) - f0
    perp = -fx * np.sin(t) + fy * np.cos(t)
    power = np.exp(-4 * np.pi ** 2 * (sigma ** 2 * par ** 2 + (sigma / gamma) ** 2 * perp ** 2))
    outside = (np.abs(fx) > 0.5) | (np.abs(fy) > 0.5)
    return float(power[outside].sum() / power.sum())


def block_periodicity(amplitude: np.ndarray, period: int = 8) -> float:
    """Relative range of mean amplitude by position modulo `period` (rows or columns).

    Near 0 for texture without a periodic grid; JPEG 8x8 blocking raises it.
    """
    amp = np.asarray(amplitude, dtype=np.float64)
    values = []
    for axis in (0, 1):
        profile = np.array([
            np.take(amp, np.arange(i, amp.shape[axis], period), axis=axis).mean()
            for i in range(period)
        ])
        values.append((profile.max() - profile.min()) / profile.mean())
    return float(max(values))


def jpeg_recompress(rgb: np.ndarray, quality: int) -> np.ndarray:
    """JPEG round trip of an (H, W, 3) float [0, 1] image; returns float [0, 1]."""
    buffer = io.BytesIO()
    Image.fromarray((np.clip(rgb, 0, 1) * 255).round().astype(np.uint8)).save(
        buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    return np.asarray(Image.open(buffer).convert("RGB"), dtype=np.float32) / 255.0


def jpeg_sensitivity(
    rgb: np.ndarray, config: FeatureConfig, stride: int | None = None
) -> pd.DataFrame:
    """Correlation of per-wavelength energy maps before and after JPEG recompression.

    Low correlation at a wavelength means its energy is dominated by
    compression-sensitive detail.
    """
    stride = stride or config.gabor.stride
    bank = GaborBank(config.gabor, config.preprocessing.boundary)
    weights = config.preprocessing.luminance_weights
    base, _ = bank.energy_maps(to_luminance(rgb, weights), stride)
    base = base.mean(axis=0)
    rows = []
    for quality in config.diagnostics.jpeg_qualities:
        other, _ = bank.energy_maps(to_luminance(jpeg_recompress(rgb, quality), weights), stride)
        other = other.mean(axis=0)
        for f, wavelength in enumerate(bank.wavelengths):
            rows.append({
                "jpeg_quality": quality, "wavelength_px": float(wavelength),
                "pearson_r": float(np.corrcoef(base[f].ravel(), other[f].ravel())[0, 1]),
                "mean_relative_change": float((other[f].mean() - base[f].mean()) / base[f].mean()),
            })
    return pd.DataFrame(rows)


# ------------------------------------------------------------- stride sampling
def sampling_error_by_stride(
    arrays: dict[str, np.ndarray], strides: tuple[int, ...], x: np.ndarray, y: np.ndarray
) -> pd.DataFrame:
    """Error of block-averaged storage + bilinear sampling vs the stride-1 map.

    Each array has shape (..., H, W). Per channel and stride: NRMSE (RMSE divided
    by the reference standard deviation) and Pearson r over the sample points.
    """
    rows = []
    for name, arr in arrays.items():
        arr = np.asarray(arr, dtype=np.float32)
        h, w = arr.shape[-2:]
        ref = FeatureMap(name, arr, w, h, 1).sample(x, y).reshape(-1, len(x))
        for stride in strides:
            got = FeatureMap(name, block_mean(arr, stride), w, h, stride).sample(x, y)
            got = got.reshape(-1, len(x))
            for channel in range(ref.shape[0]):
                r, g = ref[channel], got[channel]
                sd = r.std()
                rows.append({
                    "feature": name, "channel": channel, "stride": stride,
                    "nrmse": float(np.sqrt(np.mean((g - r) ** 2)) / sd) if sd > 0 else np.nan,
                    "pearson_r": float(np.corrcoef(r, g)[0, 1]) if sd > 0 and g.std() > 0 else np.nan,
                })
    return pd.DataFrame(rows)


def stride_cost_table(
    strides: tuple[int, ...], n_maps: int, width: int = 1680, height: int = 1050,
    dtype: str = "float16", n_images: int = 4317,
) -> pd.DataFrame:
    """Uncompressed storage of `n_maps` maps per image for each stride."""
    itemsize = np.dtype(dtype).itemsize
    rows = []
    for stride in strides:
        cells = int(np.ceil(height / stride)) * int(np.ceil(width / stride))
        per_image = n_maps * cells * itemsize
        rows.append({"stride": stride, "cells": cells, "mb_per_image": per_image / 1e6,
                     "gb_total": per_image * n_images / 1e9})
    return pd.DataFrame(rows)


def full_resolution_arrays(lum: np.ndarray, config: FeatureConfig) -> dict[str, np.ndarray]:
    """Stride-1 reference arrays for one image (about 0.5 GB peak at 1680 x 1050)."""
    boundary = config.preprocessing.boundary
    gx, gy = sobel_gradients(lum, boundary)
    bank = GaborBank(config.gabor, boundary)
    energy, _ = bank.energy_maps(lum, stride=1)
    arrays = {
        "luminance": lum,
        "grad_magnitude": gradient_magnitude(gx, gy),
        "local_contrast": np.stack([local_std(lum, s, boundary) for s in config.contrast.sigmas]),
        "gabor_by_orientation": energy.mean(axis=1),
        "gabor_by_wavelength": energy.mean(axis=0),
    }
    return arrays


def run_image_diagnostics(
    image_paths: list[str | Path], config: FeatureConfig | None = None
) -> dict[str, pd.DataFrame]:
    """Stride sampling error, JPEG sensitivity and block periodicity on real images.

    Uses the first `config.diagnostics.max_images` paths. Points are uniform
    random, so no gaze information enters.
    """
    config = config or FeatureConfig()
    diag = config.diagnostics
    errors, jpeg, periodic = [], [], []
    for path in list(image_paths)[: diag.max_images]:
        image = load_image(path, config.preprocessing.expected_size)
        rgb = image.pixels if image.pixels.ndim == 3 else np.stack([image.pixels] * 3, axis=-1)
        lum = to_luminance(rgb, config.preprocessing.luminance_weights,
                           config.preprocessing.linearize_srgb)
        arrays = full_resolution_arrays(lum, config)
        x, y = uniform_points(image.width, image.height, diag.n_sample_points, diag.seed)
        name = Path(path).name
        errors.append(sampling_error_by_stride(arrays, diag.strides, x, y).assign(image=name))
        jpeg.append(jpeg_sensitivity(rgb, config).assign(image=name))
        for f, wavelength in enumerate(config.gabor.wavelengths_px):
            periodic.append({
                "image": name, "wavelength_px": wavelength,
                "periodicity_8px": block_periodicity(arrays["gabor_by_wavelength"][f], 8),
                "periodicity_7px_control": block_periodicity(arrays["gabor_by_wavelength"][f], 7),
            })
        del arrays
    return {"stride_error": pd.concat(errors, ignore_index=True),
            "jpeg_sensitivity": pd.concat(jpeg, ignore_index=True),
            "block_periodicity": pd.DataFrame(periodic)}


def run_synthetic_diagnostics(config: FeatureConfig | None = None) -> dict[str, pd.DataFrame]:
    """Image-free Gabor diagnostics: tuning widths, frequency tuning, phase
    invariance and Nyquist leakage for every configured wavelength."""
    config = config or FeatureConfig()
    wavelengths = config.gabor.wavelengths_px
    return {
        "orientation_tuning": orientation_tuning_summary(config),
        "frequency_tuning": frequency_tuning(config),
        "phase_invariance": pd.DataFrame([phase_invariance(config, w) for w in wavelengths]),
        "nyquist_leakage": pd.DataFrame([
            {"wavelength_px": w, "theta_deg": t, "leakage_fraction": nyquist_leakage(w, t, config)}
            for w in wavelengths for t in (0.0, 45.0)
        ]),
    }


# ----------------------------------------------------------- recommendations
_FEATURE_FAMILY = {
    "luminance": "luminance", "grad_magnitude": "gradients", "local_contrast": "local_contrast",
    "gabor_by_orientation": "gabor", "gabor_by_wavelength": "gabor",
}


def recommend(
    config: FeatureConfig,
    synthetic: dict[str, pd.DataFrame],
    real: dict[str, pd.DataFrame] | None = None,
) -> pd.DataFrame:
    """Turn diagnostic tables into review recommendations (topic, status, message).

    Thresholds come from `config.diagnostics`. Nothing here changes any parameter:
    a changed Gabor setting would invalidate the gabor and orientation_contrast
    files and must be an explicit decision.
    """
    d = config.diagnostics
    rows: list[dict[str, str]] = []

    def add(topic: str, ok: bool | None, message: str) -> None:
        status = "insufficient data" if ok is None else ("ok" if ok else "review")
        rows.append({"topic": topic, "status": status, "message": message})

    for _, row in synthetic["orientation_tuning"].iterrows():
        ok = row["midpoint_ratio"] >= d.min_midpoint_ratio
        add(f"orientation coverage, wavelength {row['wavelength_px']:g} px", bool(ok),
            f"response halfway between channels is {row['midpoint_ratio']:.2f} of the peak "
            f"(threshold {d.min_midpoint_ratio:.2f}); FWHM {row['fwhm_grating_deg']:.1f} deg, channel spacing "
            f"{row['channel_spacing_deg']:.1f} deg."
            + ("" if ok else " Consider more orientations or a smaller aspect ratio; both change the Gabor files."))

    leak = synthetic["nyquist_leakage"].groupby("wavelength_px").leakage_fraction.max()
    phase = synthetic["phase_invariance"].set_index("wavelength_px")["phase_cv"]
    for wavelength in config.gabor.wavelengths_px:
        problems = []
        if phase[wavelength] > d.max_phase_cv:
            problems.append(f"phase CV {phase[wavelength]:.3f} > {d.max_phase_cv}")
        if leak[wavelength] > d.max_nyquist_leakage:
            problems.append(f"Nyquist leakage {leak[wavelength]:.1e} > {d.max_nyquist_leakage:g}")
        if real is not None:
            jpeg = real["jpeg_sensitivity"]
            r = jpeg[jpeg.wavelength_px == wavelength].pearson_r.min()
            if r < d.min_jpeg_correlation:
                problems.append(f"JPEG correlation {r:.2f} < {d.min_jpeg_correlation}")
            per = real["block_periodicity"]
            per = per[per.wavelength_px == wavelength]
            ratio = per.periodicity_8px.mean() / max(per.periodicity_7px_control.mean(), 1e-12)
            if ratio > d.max_periodicity_ratio:
                problems.append(f"8 px periodicity is {ratio:.1f}x its 7 px control (JPEG blocking?)")
        add(f"wavelength stability, {wavelength:g} px", not problems,
            "; ".join(problems) if problems else "phase invariant, no kernel aliasing"
            + ("" if real is not None else " (JPEG and blocking checks need real images)"))

    if real is None:
        add("storage stride", None, "run the real-image diagnostics to evaluate stride")
    else:
        table = real["stride_error"].groupby(["feature", "stride"]).nrmse.mean().unstack()
        current = {"luminance": config.luminance.stride, "gradients": config.gradients.stride,
                   "local_contrast": config.contrast.stride, "gabor": config.gabor.stride}
        for family, stride_now in current.items():
            features = [f for f, fam in _FEATURE_FAMILY.items() if fam == family and f in table.index]
            worst = table.loc[features].max(axis=0)
            allowed = [s for s in worst.index if worst[s] <= d.max_nrmse]
            best = max(allowed) if allowed else None
            ok = best is not None and stride_now <= best
            add(f"storage stride, {family}", bool(ok),
                f"current stride {stride_now}; NRMSE at the current stride "
                f"{worst.get(stride_now, float('nan')):.3f} (threshold {d.max_nrmse}); "
                + (f"largest stride within the threshold: {best}" if best else
                   "no tested stride meets the threshold"))
    return pd.DataFrame(rows)


def save_diagnostics(results: dict[str, pd.DataFrame], output_dir: str | Path) -> list[Path]:
    """Write each diagnostic table as CSV; returns the paths."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, table in results.items():
        path = out / f"{name}.csv"
        table.to_csv(path, index=False)
        paths.append(path)
    return paths
