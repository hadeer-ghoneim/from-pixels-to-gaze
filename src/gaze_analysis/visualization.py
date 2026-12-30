"""Plotting functions. Each returns a matplotlib Figure and needs no GUI backend."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from .fixation_processing import IMAGE_HEIGHT, IMAGE_WIDTH


def _figure(figsize: tuple[float, float] = (8, 5)) -> tuple[Figure, Any]:
    fig = Figure(figsize=figsize, layout="constrained")
    return fig, fig.subplots()


def _finite(values: Any) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    return arr[np.isfinite(arr)]


def plot_density_map(
    density: np.ndarray, title: str,
    width: int = IMAGE_WIDTH, height: int = IMAGE_HEIGHT,
) -> Figure:
    """Heatmap with the image center marked (origin top-left)."""
    fig, ax = _figure()
    image = ax.imshow(
        density, extent=(0, width, height, 0), origin="upper", cmap="magma"
    )
    ax.plot(width / 2, height / 2, "+", color="cyan", markersize=12, label="Image center")
    ax.set(title=title, xlabel="X (pixels)", ylabel="Y (pixels)")
    ax.legend(loc="upper right")
    fig.colorbar(image, ax=ax, label="Proportion of fixations", shrink=0.8)
    return fig


def plot_spatial_marginals(
    x: Any, y: Any, title: str,
    width: int = IMAGE_WIDTH, height: int = IMAGE_HEIGHT, bins: int = 60,
) -> Figure:
    """Horizontal and vertical fixation position histograms."""
    fig = Figure(figsize=(10, 4), layout="constrained")
    axes = fig.subplots(1, 2)
    for ax, values, size, label in zip(axes, (x, y), (width, height), ("X", "Y")):
        ax.hist(_finite(values), bins=bins, range=(0, size))
        ax.axvline(size / 2, color="black", linestyle="--", label="Center")
        ax.set(xlabel=f"{label} (pixels)", ylabel="Fixations")
        ax.legend()
    fig.suptitle(title)
    return fig


def plot_histogram(values: Any, title: str, xlabel: str, bins: int = 50) -> Figure:
    """Histogram with median line, used for distances, T and displacements."""
    fig, ax = _figure()
    finite = _finite(values)
    if finite.size:
        ax.hist(finite, bins=bins)
        median = np.median(finite)
        ax.axvline(median, color="black", linestyle="--", label=f"Median = {median:.3g}")
        ax.legend()
    ax.set(title=title, xlabel=xlabel, ylabel="Count")
    return fig


def plot_distance_bins(table: pd.DataFrame, title: str) -> Figure:
    """Area-corrected fixation density by distance from center."""
    fig, ax = _figure()
    ax.bar(
        table["bin_left"], table["relative_density"],
        width=table["bin_right"] - table["bin_left"], align="edge", edgecolor="white",
    )
    ax.axhline(1, color="black", linestyle="--", label="Uniform over image area")
    ax.set(
        title=title, xlabel="Distance / half-diagonal",
        ylabel="Proportion / area fraction",
    )
    ax.legend()
    return fig


def plot_count_distribution(table: pd.DataFrame, title: str) -> Figure:
    """Trials per fixation count."""
    fig, ax = _figure()
    ax.bar(table["n_fixations"], table["n_trials"])
    ax.set(title=title, xlabel="Fixations per trial", ylabel="Trials")
    return fig


def plot_order_profile(table: pd.DataFrame, title: str) -> Figure:
    """Center distance and contributing trial count by fixation index."""
    fig = Figure(figsize=(8, 6), layout="constrained")
    top, bottom = fig.subplots(2, 1, sharex=True)
    top.plot(table["fix_index"], table["mean_center_dist"], marker="o", label="Mean distance")
    top.set(title=title, ylabel="Distance / half-diagonal")
    top.legend()
    bottom.bar(table["fix_index"], table["n_trials"])
    bottom.set(xlabel="Fixation index (0 = initial)", ylabel="Trials")
    return fig


def plot_participant_comparison(
    table: pd.DataFrame, metric: str, title: str, ylabel: str
) -> Figure:
    """Bar per participant with the across-participant mean."""
    fig, ax = _figure()
    labels = table["participant"].astype(str)
    values = table[metric].astype(float)
    ax.bar(labels, values)
    ax.axhline(values.mean(), color="black", linestyle="--", label="Participant mean")
    ax.set(title=title, xlabel="Participant", ylabel=ylabel)
    ax.legend()
    return fig


# ---------------------------------------------------------------------------
# Image-level analysis, time-semantics evidence and scanpaths
# ---------------------------------------------------------------------------
def plot_image_level_distribution(image_table: pd.DataFrame, metric: str, title: str) -> Figure:
    """Histogram of the per-image mean of a metric (one value per image)."""
    fig, ax = _figure()
    values = image_table[f"{metric}_mean"].to_numpy(dtype=float)
    finite = values[np.isfinite(values)]
    if finite.size:
        ax.hist(finite, bins=50)
        ax.axvline(np.median(finite), color="black", linestyle="--",
                   label=f"Median = {np.median(finite):.3g}")
        ax.legend()
    ax.set(title=title, xlabel=f"Image mean of {metric}", ylabel="Images")
    return fig


def plot_image_mean_vs_sd(image_table: pd.DataFrame, metric: str, title: str) -> Figure:
    """Per-image between-participant SD against the per-image mean."""
    fig, ax = _figure()
    ax.scatter(image_table[f"{metric}_mean"], image_table[f"{metric}_sd"], s=6, alpha=0.4)
    ax.set(title=title, xlabel=f"Image mean of {metric}",
           ylabel=f"Between-participant SD of {metric}")
    return fig


def plot_variance_components(table: pd.DataFrame, title: str) -> Figure:
    """Share of variance by component for each metric (descriptive)."""
    pivot = table.pivot(index="metric", columns="component", values="share")
    order = [c for c in ("image", "participant", "residual") if c in pivot.columns]
    fig, ax = _figure((8, 4.5))
    left = np.zeros(len(pivot))
    for component in order:
        values = pivot[component].fillna(0).to_numpy()
        ax.barh(pivot.index, values, left=left, label=component)
        left += values
    ax.set(title=title, xlabel="Share of total variance", xlim=(0, 1))
    ax.legend(loc="lower right")
    return fig




def plot_scanpath(
    trial_fixations: pd.DataFrame, title: str,
    width: int = IMAGE_WIDTH, height: int = IMAGE_HEIGHT, background: np.ndarray | None = None,
) -> Figure:
    """Fixation order for one trial; numbers give fixation index (0 = initial).

    `background` (optional) is an (H, W) or (H, W, 3) array in [0, 1] drawn in the
    same pixel coordinates (origin top-left).
    """
    fig, ax = _figure((9, 6))
    if background is not None:
        ax.imshow(background, extent=(0, width, height, 0), cmap="gray" if background.ndim == 2 else None)
    ordered = trial_fixations.sort_values("fix_index")
    x, y = ordered["x"].to_numpy(dtype=float), ordered["y"].to_numpy(dtype=float)
    ax.plot(x, y, "-", color="tab:orange", linewidth=1.2)
    ax.scatter(x, y, c=ordered["fix_index"], cmap="viridis", s=40, zorder=3)
    for index, xi, yi in zip(ordered["fix_index"], x, y):
        ax.annotate(str(int(index)), (xi, yi), textcoords="offset points", xytext=(4, 4), fontsize=7)
    ax.set(title=title, xlabel="X (pixels)", ylabel="Y (pixels)", xlim=(0, width), ylim=(height, 0))
    return fig




def plot_feature_fixation_comparison(
    original_image: np.ndarray,
    feature_map: Any,
    fixation_density: np.ndarray,
    title: str = "",
) -> Figure:
    """Compare the original image, one spatial feature map and human fixation density.

    The feature map and density may have different storage grids; both are drawn
    over the same full-image extent. `fixation_density` should be a normalized
    2D map, preferably smoothed with a documented bandwidth.
    """
    h, w = original_image.shape[:2]
    if (feature_map.image_width, feature_map.image_height) != (w, h):
        raise ValueError("Feature map dimensions do not match the original image")
    if feature_map.data.ndim != 2:
        raise ValueError("Select a scalar 2D feature map before comparison")
    density = np.asarray(fixation_density, dtype=float)
    if density.ndim != 2 or not np.isfinite(density).all() or (density < 0).any():
        raise ValueError("fixation_density must be a finite, non-negative 2D map")
    fig = Figure(figsize=(15, 5), layout="constrained")
    axes = fig.subplots(1, 3)
    axes[0].imshow(original_image, extent=(0, w, h, 0),
                   cmap="gray" if original_image.ndim == 2 else None)
    axes[0].set(title="Original stimulus", xlabel="x (px)", ylabel="y (px)")
    feature = axes[1].imshow(feature_map.data.astype(np.float32), extent=(0, w, h, 0),
                             cmap="magma", interpolation="nearest")
    axes[1].set(title=f"Image feature: {feature_map.name}", xlabel="x (px)", ylabel="y (px)")
    fig.colorbar(feature, ax=axes[1], shrink=0.8)
    density_image = axes[2].imshow(density, extent=(0, w, h, 0), cmap="hot", interpolation="nearest")
    axes[2].set(title="Human fixation density", xlabel="x (px)", ylabel="y (px)")
    fig.colorbar(density_image, ax=axes[2], shrink=0.8)
    if title:
        fig.suptitle(title)
    return fig
