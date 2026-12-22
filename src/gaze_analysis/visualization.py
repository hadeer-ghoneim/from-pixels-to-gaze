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
