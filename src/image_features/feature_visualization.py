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
