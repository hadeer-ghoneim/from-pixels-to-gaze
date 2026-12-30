"""Inspection plots for feature maps (no fixation data involved).

Every image-space panel uses extent (0, W, H, 0): x to the right, y downward,
in full-resolution pixel coordinates, whatever the storage stride, so panels
of different strides overlay the original image directly. Functions return
`matplotlib.figure.Figure` objects (no GUI backend needed).
"""
from __future__ import annotations

from typing import Any

import numpy as np
from matplotlib.figure import Figure

from .feature_maps import FeatureMap
from .fft_features import frequency_grid


def _extent(width: int, height: int) -> tuple[float, float, float, float]:
    return (0, width, height, 0)


def _label(ax: Any, title: str) -> None:
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("x (px, columns)")
    ax.set_ylabel("y (px, rows)")


def show_image(ax: Any, pixels: np.ndarray, title: str = "Original image") -> None:
    """Show (H, W) gray or (H, W, 3) pixels in [0, 1]."""
    h, w = pixels.shape[:2]
    ax.imshow(pixels, cmap="gray" if pixels.ndim == 2 else None, vmin=0, vmax=1,
              extent=_extent(w, h))
    _label(ax, title)


def show_map(ax: Any, data: np.ndarray, width: int, height: int, title: str,
             cmap: str = "magma", vmin: float | None = None, vmax: float | None = None) -> Any:
    image = ax.imshow(data.astype(np.float32), cmap=cmap, vmin=vmin, vmax=vmax,
                      extent=_extent(width, height), interpolation="nearest")
    _label(ax, title)
    return image


def _panel(fig: Figure, ax: Any, fm: FeatureMap, title: str, index: tuple = (),
           cmap: str = "magma") -> None:
    image = show_map(ax, fm.data[index], fm.image_width, fm.image_height, title, cmap)
    fig.colorbar(image, ax=ax, shrink=0.8)


def plot_feature_overview(
    pixels: np.ndarray, maps: dict[str, FeatureMap], title: str = ""
) -> Figure:
    """Original, luminance, local contrast, aggregate Gabor energy and gradient maps."""
    fig = Figure(figsize=(15, 9), layout="constrained")
    axes = fig.subplots(2, 3).ravel()
    show_image(axes[0], pixels)
    _panel(fig, axes[1], maps["luminance"], "Luminance [0, 1]", cmap="gray")
    _panel(fig, axes[2], maps["local_contrast"], "Local contrast (smallest sigma)", (0,))
    _panel(fig, axes[3], maps["gabor_aggregate_energy"], "Aggregate Gabor energy")
    _panel(fig, axes[4], maps["grad_magnitude"], "Gradient magnitude")
    plot_gradient_orientation(maps["grad_x"], maps["grad_y"], ax=axes[5])
    if title:
        fig.suptitle(title)
    return fig


def plot_gradient_orientation(
    gx: FeatureMap, gy: FeatureMap, ax: Any = None, mask_quantile: float = 0.5
) -> Figure | None:
    """Gradient direction (radians, cyclic colors); weak gradients are masked."""
    fig = None
    if ax is None:
        fig = Figure(figsize=(7, 5), layout="constrained")
        ax = fig.subplots()
    x, y = gx.data.astype(np.float32), gy.data.astype(np.float32)
    magnitude = np.hypot(x, y)
    angle = np.ma.masked_where(magnitude < np.quantile(magnitude, mask_quantile),
                               np.arctan2(y, x))
    image = show_map(ax, angle, gx.image_width, gx.image_height,
                     f"Gradient direction (weakest {mask_quantile:.0%} masked)",
                     cmap="twilight", vmin=-np.pi, vmax=np.pi)
    (fig or ax.figure).colorbar(image, ax=ax, shrink=0.8, label="rad (0 = +x, pi/2 = +y/down)")
    return fig


def plot_gabor_grid(
    energy: FeatureMap, orientations_deg: np.ndarray, wavelengths_px: np.ndarray
) -> Figure:
    """All orientation x wavelength energy maps with a shared color scale per column."""
    n_o, n_f = energy.data.shape[:2]
    fig = Figure(figsize=(3.2 * n_f, 2.4 * n_o), layout="constrained")
    axes = fig.subplots(n_o, n_f, squeeze=False)
    for f in range(n_f):
        vmax = float(np.nanpercentile(energy.data[:, f].astype(np.float32), 99.5))
        for o in range(n_o):
            ax = axes[o, f]
            show_map(ax, energy.data[o, f], energy.image_width, energy.image_height,
                     f"theta={orientations_deg[o]:.1f} deg, lambda={wavelengths_px[f]:g} px",
                     vmin=0, vmax=vmax)
            ax.set_xlabel("")
            ax.set_ylabel("")
    fig.suptitle("Gabor energy (rows: orientation, columns: wavelength)")
    return fig


def plot_gabor_marginals(
    orientation_map: FeatureMap, frequency_map: FeatureMap,
    orientations_deg: np.ndarray, wavelengths_px: np.ndarray, ncols: int = 4,
) -> Figure:
    """Orientation-specific and frequency-specific energy maps."""
    blocks = (
        (orientation_map, [f"theta = {t:.1f} deg" for t in orientations_deg],
         "Orientation-specific energy (mean over frequencies)"),
        (frequency_map, [f"lambda = {w:g} px" for w in wavelengths_px],
         "Frequency-specific energy (mean over orientations)"),
    )
    rows = [int(np.ceil(fm.data.shape[0] / ncols)) for fm, _, _ in blocks]
    fig = Figure(figsize=(3.2 * ncols, 2.6 * sum(rows) + 1), layout="constrained")
    subfigs = fig.subfigures(2, 1, height_ratios=rows)
    for sub, (fm, labels, title), n_rows in zip(subfigs, blocks, rows):
        axes = sub.subplots(n_rows, ncols, squeeze=False).ravel()
        vmax = float(np.nanpercentile(fm.data.astype(np.float32), 99.5))
        for i, ax in enumerate(axes):
            if i < fm.data.shape[0]:
                show_map(ax, fm.data[i], fm.image_width, fm.image_height,
                         labels[i], vmin=0, vmax=vmax)
            else:
                ax.axis("off")
        sub.suptitle(title)
    return fig


def plot_fft_power_spectrum(power: np.ndarray, log: bool = True) -> Figure:
    """Centered log power spectrum from `fft_features.fft_power_spectrum` (unshifted)."""
    h, w = power.shape
    shifted = np.fft.fftshift(power)
    fx = np.fft.fftshift(np.fft.fftfreq(w))
    fy = np.fft.fftshift(np.fft.fftfreq(h))
    fig = Figure(figsize=(7, 5), layout="constrained")
    ax = fig.subplots()
    values = np.log10(shifted + 1e-12) if log else shifted
    image = ax.imshow(values, cmap="viridis", extent=(fx[0], fx[-1], fy[-1], fy[0]))
    ax.set(title="2D power spectrum (global descriptor, not a spatial map)",
           xlabel="fx (cycles/pixel)", ylabel="fy (cycles/pixel)")
    fig.colorbar(image, ax=ax, shrink=0.8, label="log10 power" if log else "power")
    return fig


def plot_radial_profile(scalars: dict[str, np.ndarray]) -> Figure:
    """Radial power profile with band edges (log-log)."""
    fig = Figure(figsize=(7, 4.5), layout="constrained")
    ax = fig.subplots()
    ax.loglog(scalars["radial_freq"], scalars["radial_power"], marker="o")
    for edge in scalars["band_edges"][1:-1]:
        ax.axvline(edge, color="gray", linestyle="--")
    ax.set(title=f"Radial power profile (slope = {float(scalars['spectral_slope']):.2f})",
           xlabel="Radial frequency (cycles/pixel)", ylabel="Mean power")
    return fig


def plot_radial_frequency_map(h: int, w: int) -> Figure:
    """Reference plot of radial frequency in shifted layout."""
    fig = Figure(figsize=(6, 4), layout="constrained")
    ax = fig.subplots()
    image = ax.imshow(np.fft.fftshift(frequency_grid(h, w)), cmap="cividis")
    ax.set_title("Radial frequency (cycles/pixel)")
    fig.colorbar(image, ax=ax, shrink=0.8)
    return fig


# ---------------------------------------------------------------------------
# New families: orientation contrast, center-surround, local FFT
# ---------------------------------------------------------------------------
def _cmap(name: str) -> Any:
    """Colormap whose NaN color is light gray, so invalid values are visibly distinct."""
    from matplotlib import colormaps
    return colormaps[name].with_extremes(bad="lightgray")


def _stat_panel(fig: Figure, ax: Any, fm: FeatureMap, index: tuple, title: str,
                cmap: str = "magma", symmetric: bool = False,
                vmin: float | None = None, vmax: float | None = None) -> None:
    data = fm.data[index].astype(np.float32)
    if symmetric:
        limit = float(np.nanpercentile(np.abs(data), 99)) or 1.0
        vmin, vmax = -limit, limit
    image = show_map(ax, data, fm.image_width, fm.image_height, title, _cmap(cmap), vmin, vmax)
    fig.colorbar(image, ax=ax, shrink=0.8)


def plot_orientation_contrast(
    maps: dict[str, FeatureMap], scale_index: int = 0,
    scales_px: np.ndarray | None = None, wavelengths_px: np.ndarray | None = None,
) -> Figure:
    """Pooled orientation-contrast maps for one (center, surround) scale; NaN in gray."""
    label = ""
    if scales_px is not None:
        label = f" (center {scales_px[scale_index][0]:g} px, surround {scales_px[scale_index][1]:g} px)"
    fig = Figure(figsize=(15, 8), layout="constrained")
    axes = fig.subplots(2, 3).ravel()
    s = scale_index
    _stat_panel(fig, axes[0], maps["oc_l1"], (s, 0), "Normalized L1 contrast (pooled)", "viridis", vmin=0, vmax=1)
    _stat_panel(fig, axes[1], maps["oc_angle_diff_deg"], (s, 0),
                "Dominant-orientation difference (deg, pooled)", "viridis", vmin=0, vmax=90)
    _stat_panel(fig, axes[2], maps["oc_energy_contrast"], (s, 0),
                "Energy contrast log(center/surround)", "coolwarm", symmetric=True)
    _stat_panel(fig, axes[3], maps["oc_coherence_center"], (s, 0), "Center coherence", "magma", vmin=0, vmax=1)
    _stat_panel(fig, axes[4], maps["oc_coherence_surround"], (s, 0), "Surround coherence", "magma", vmin=0, vmax=1)
    l1 = maps["oc_l1"].data[s].astype(np.float32)
    valid = np.isfinite(l1[0])
    axes[5].axis("off")
    axes[5].text(0.0, 0.6, f"valid locations: {valid.mean():.1%}\nmean L1: {np.nanmean(l1[0]):.3f}\n"
                 "NaN (gray) = energy below the validity floor", fontsize=10)
    fig.suptitle("Orientation contrast" + label)
    return fig


def plot_orientation_contrast_by_wavelength(
    maps: dict[str, FeatureMap], scale_index: int, wavelengths_px: np.ndarray
) -> Figure:
    """Normalized L1 and angle difference per wavelength (requires per_wavelength storage)."""
    l1, ang = maps["oc_l1"], maps["oc_angle_diff_deg"]
    n = l1.data.shape[1] - 1
    if n < 1:
        raise ValueError("Per-wavelength maps were not stored (per_wavelength=False)")
    fig = Figure(figsize=(3.4 * n, 5.5), layout="constrained")
    axes = fig.subplots(2, n, squeeze=False)
    for f in range(n):
        _stat_panel(fig, axes[0, f], l1, (scale_index, f + 1), f"L1, lambda = {wavelengths_px[f]:g} px",
                    "viridis", vmin=0, vmax=1)
        _stat_panel(fig, axes[1, f], ang, (scale_index, f + 1),
                    f"angle diff, lambda = {wavelengths_px[f]:g} px", "viridis", vmin=0, vmax=90)
    fig.suptitle("Per-wavelength orientation contrast (meaningful only where that wavelength has energy)")
    return fig


def plot_center_surround(
    maps: dict[str, FeatureMap], derived: dict[str, FeatureMap], scale_index: int = 0,
    scales_px: np.ndarray | None = None,
) -> Figure:
    """Signed and absolute DoG plus center, surround and relative contrast for one scale."""
    label = ""
    if scales_px is not None:
        label = f" (center {scales_px[scale_index][0]:g} px, surround {scales_px[scale_index][1]:g} px)"
    fig = Figure(figsize=(15, 8), layout="constrained")
    axes = fig.subplots(2, 3).ravel()
    s = (scale_index,)
    _stat_panel(fig, axes[0], maps["dog_signed"], s, "Signed DoG (center - surround)", "coolwarm", symmetric=True)
    _stat_panel(fig, axes[1], maps["dog_abs"], s, "Absolute DoG", "magma")
    _stat_panel(fig, axes[2], maps["cs_contrast_center"], s, "Center contrast (std)", "magma")
    _stat_panel(fig, axes[3], maps["cs_contrast_surround"], s, "Surround contrast (std)", "magma")
    _stat_panel(fig, axes[4], derived["cs_contrast_diff"], s, "Center - surround contrast", "coolwarm", symmetric=True)
    _stat_panel(fig, axes[5], derived["cs_contrast_log_ratio"], s, "log contrast ratio", "coolwarm", symmetric=True)
    fig.suptitle("Center-surround" + label)
    return fig


def plot_local_fft_bands(
    maps: dict[str, FeatureMap], window_index: int, window_sizes: np.ndarray,
    band_valid: np.ndarray, band_counts: np.ndarray,
) -> Figure:
    """Low/mid/high band RMS and border coverage for one window size.

    Invalid bands are not drawn as maps; the panel states why (bin count).
    """
    names = ("low", "mid", "high")
    ws = int(window_sizes[window_index])
    fig = Figure(figsize=(16, 4.2), layout="constrained")
    axes = fig.subplots(1, 4)
    band = maps["local_fft_band_rms"]
    vmax = float(np.nanpercentile(band.data[window_index].astype(np.float32), 99.5)) or 1.0
    for b in range(3):
        if band_valid[window_index, b]:
            _stat_panel(fig, axes[b], band, (window_index, b), f"{names[b]} band RMS, {ws} px window",
                        "magma", vmin=0, vmax=vmax)
        else:
            axes[b].axis("off")
            axes[b].text(0.5, 0.5, f"{names[b]} band INVALID\n{ws} px window has only\n"
                         f"{int(band_counts[window_index, b])} frequency bins\n(stored as NaN, never 0)",
                         ha="center", va="center", fontsize=10)
    _stat_panel(fig, axes[3], maps["local_fft_inside_fraction"], (window_index,),
                "Window fraction inside image", "viridis", vmin=0, vmax=1)
    return fig


def plot_local_fft_window_comparison(
    maps: dict[str, FeatureMap], band_index: int, window_sizes: np.ndarray, band_valid: np.ndarray,
) -> Figure:
    """One band across window sizes, on a shared color scale."""
    names = ("low", "mid", "high")
    n = len(window_sizes)
    fig = Figure(figsize=(5.2 * n, 4.2), layout="constrained")
    axes = fig.subplots(1, n, squeeze=False)[0]
    band = maps["local_fft_band_rms"]
    vmax = float(np.nanpercentile(band.data[:, band_index].astype(np.float32), 99.5)) or 1.0
    for k in range(n):
        if band_valid[k, band_index]:
            _stat_panel(fig, axes[k], band, (k, band_index),
                        f"{names[band_index]} band, {int(window_sizes[k])} px", "magma", vmin=0, vmax=vmax)
        else:
            axes[k].axis("off")
            axes[k].text(0.5, 0.5, f"{int(window_sizes[k])} px: band invalid", ha="center", va="center")
    return fig


# ---------------------------------------------------------------------------
# Gabor wavelength and stride diagnostics
# ---------------------------------------------------------------------------
def plot_stride_error(table: Any) -> Figure:
    """NRMSE of block-averaged storage vs stride 1, one line per feature."""
    pivot = table.groupby(["feature", "stride"]).nrmse.mean().unstack()
    fig = Figure(figsize=(7, 4.5), layout="constrained")
    ax = fig.subplots()
    for feature, row in pivot.iterrows():
        ax.plot(row.index, row.values, marker="o", label=feature)
    ax.set(xlabel="Storage stride (px)", ylabel="NRMSE vs stride 1", xscale="log",
           title="Sampling error from block-averaged storage")
    ax.set_xticks(list(pivot.columns))
    ax.set_xticklabels([str(c) for c in pivot.columns])
    ax.legend(fontsize=8)
    return fig


def plot_wavelength_stride_crops(
    energy_by_wavelength: np.ndarray, wavelengths_px: np.ndarray, strides: tuple[int, ...],
    crop: tuple[int, int, int, int],
) -> Figure:
    """Gabor energy of each wavelength in an image crop at several storage strides.

    energy_by_wavelength: (n_f, H, W) full-resolution maps; crop = (y0, y1, x0, x1).
    Each panel is the stride-s block average shown with nearest-neighbor cells.
    """
    from .image_preprocessing import block_mean
    y0, y1, x0, x1 = crop
    n_f = energy_by_wavelength.shape[0]
    fig = Figure(figsize=(3.2 * len(strides), 2.8 * n_f), layout="constrained")
    axes = fig.subplots(n_f, len(strides), squeeze=False)
    for f in range(n_f):
        vmax = float(np.percentile(energy_by_wavelength[f, y0:y1, x0:x1], 99.5))
        for j, stride in enumerate(strides):
            coarse = block_mean(energy_by_wavelength[f].astype(np.float32), stride)
            sub = coarse[y0 // stride:int(np.ceil(y1 / stride)), x0 // stride:int(np.ceil(x1 / stride))]
            ax = axes[f, j]
            ax.imshow(sub, cmap="magma", vmin=0, vmax=vmax, interpolation="nearest",
                      extent=((x0 // stride) * stride, (x0 // stride) * stride + sub.shape[1] * stride,
                              (y0 // stride) * stride + sub.shape[0] * stride, (y0 // stride) * stride))
            ax.set_title(f"lambda = {wavelengths_px[f]:g} px, stride {stride}", fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle("Gabor energy by wavelength at different storage strides (same crop)")
    return fig


def plot_frequency_tuning(table: Any) -> Figure:
    """Wavelength tuning of each Gabor filter (from diagnostics.frequency_tuning)."""
    fig = Figure(figsize=(7, 4), layout="constrained")
    ax = fig.subplots()
    for column in table.columns[1:]:
        ax.semilogx(table["grating_wavelength_px"], table[column], marker="o", ms=3, label=column)
    ax.set(xlabel="Grating wavelength (px)", ylabel="Mean interior energy",
           title="Wavelength tuning of each filter (orientation 0)")
    ax.legend(fontsize=8)
    return fig


def plot_jpeg_sensitivity(table: Any) -> Figure:
    """Correlation of per-wavelength energy before and after JPEG recompression."""
    pivot = table.groupby(["jpeg_quality", "wavelength_px"]).pearson_r.mean().unstack(0)
    fig = Figure(figsize=(6, 4), layout="constrained")
    ax = fig.subplots()
    for quality in pivot.columns:
        ax.plot(pivot.index, pivot[quality], marker="o", label=f"JPEG quality {quality}")
    ax.set(xscale="log", xlabel="Gabor wavelength (px)", ylabel="Pearson r with original",
           title="Sensitivity of Gabor energy to JPEG recompression", ylim=(None, 1.0))
    ax.legend()
    return fig


# ---------------------------------------------------------------------------
# Color-opponent feature maps
def plot_color_feature_maps(maps: dict[str, FeatureMap], scale_index: int = 0) -> Figure:
    """Display RG, BY, chroma and local opponent-channel contrast maps."""
    required = ("color_rg", "color_by", "color_chroma", "color_contrast_rg",
                "color_contrast_by", "color_contrast")
    missing = [key for key in required if key not in maps]
    if missing:
        raise KeyError(f"Missing color feature maps: {missing}")
    base = maps["color_rg"]
    fig = Figure(figsize=(13, 8), layout="constrained")
    axes = fig.subplots(2, 3).ravel()
    panels = (
        ("color_rg", "Red–Green opponency", "coolwarm"),
        ("color_by", "Blue–Yellow opponency", "coolwarm"),
        ("color_chroma", "Opponent chroma", "magma"),
        ("color_contrast_rg", "Local R–G contrast", "magma"),
        ("color_contrast_by", "Local B–Y contrast", "magma"),
        ("color_contrast", "Combined local color contrast", "magma"),
    )
    for ax, (key, title, cmap) in zip(axes, panels):
        data = maps[key].data
        if data.ndim == 3:
            if not 0 <= scale_index < data.shape[0]:
                raise IndexError(f"scale_index {scale_index} outside 0..{data.shape[0]-1}")
            data = data[scale_index]
        if key in ("color_rg", "color_by"):
            limit = float(np.nanpercentile(np.abs(data), 99)) if np.isfinite(data).any() else 1.0
            limit = max(limit, 1e-8)
            image = show_map(ax, data, base.image_width, base.image_height, title, cmap,
                             vmin=-limit, vmax=limit)
        else:
            image = show_map(ax, data, base.image_width, base.image_height, title, cmap, vmin=0)
        fig.colorbar(image, ax=ax, shrink=0.8)
    fig.suptitle("Computational color-opponent features (uncalibrated representations)")
    return fig
