"""Spatial fixation, scanpath-order, saccade-displacement, and revisit analyses.

No timestamps, fixation durations, temporal windows, or visual-angle conversions are used.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from . import center_bias as cb
from . import fixation_processing as fp
from . import participant_analysis as pa
from . import sequence_analysis as sa
from . import displacement_analysis as da
from . import ior_analysis as ior
from . import spatial_distribution as sd
from . import visualization as viz

@dataclass
class GazeAnalysisConfig:
    """Spatial analysis settings. All distances are image-pixel coordinates."""
    output_dir: str | Path = "outputs/gaze_analysis"
    width: int = fp.IMAGE_WIDTH
    height: int = fp.IMAGE_HEIGHT
    bin_size: int = 10
    sigma_px: float = 30.0
    distance_edges: tuple[float, ...] = cb.DEFAULT_EDGES
    hist_bins: int = 50
    save_outputs: bool = True
    save_figures: bool = True
    max_scanpath_figures: int = 20
    ior_radius_px: float = 50.0
    ior_min_intervening_fixations: int = 1
    ior_max_intervening_fixations: int = 5

@dataclass
class GazeResults:
    trials: pd.DataFrame
    fixations: pd.DataFrame
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    maps: dict[str, np.ndarray] = field(default_factory=dict)
    figures: dict[str, Figure] = field(default_factory=dict)

def _analyze_spatial(results: GazeResults, config: GazeAnalysisConfig) -> None:
    """Produce spatial fixation summaries only; no order-based subgroups."""
    w, h = config.width, config.height
    # Off-screen fixations are flagged (in_bounds) but kept in results.fixations. Here they
    # are masked to NaN so that center distance, displacements, scanpaths and revisits agree
    # with the density maps, which already exclude them. Rows are NOT dropped, so fix_index
    # stays contiguous and an off-screen fixation still counts as an intervening one.
    analysis = results.fixations.copy()
    outside = ~analysis["in_bounds"].astype(bool)
    analysis.loc[outside, ["x", "y"]] = np.nan
    fixations = cb.add_center_distance(analysis, w, h)
    subset = "all"
    participants = cb.participant_center_bias(fixations)
    spatial_rows = []
    splits = [("all_splits", fixations)] + [
        (str(split), frame) for split, frame in fixations.groupby("split")
    ]
    for split, frame in splits:
        density = sd.density_maps(frame["x"], frame["y"], w, h,
                                  config.bin_size, config.sigma_px)
        for kind, values in density.items():
            results.maps[f"{subset}__{split}__{kind}"] = values
        spatial_rows.append({
            "split": split,
            **sd.spatial_summary(frame["x"], frame["y"], w, h, config.bin_size),
        })
    tables = {
        "spatial_summary": pd.DataFrame(spatial_rows),
        "center_distance_summary": cb.distance_summary(fixations),
        "center_distance_bins": cb.distance_bins(
            fixations["center_dist_norm"], config.distance_edges, w, h),
        "participant_center_bias": participants,
        "participant_center_bias_variability": pa.variability_summary(participants),
    }
    # Sequence/spatial analyses use fixation ordinal index and x/y only; T is never read.
    scanpaths = sa.scanpath_summary(fixations)
    order_profile = sa.fixation_order_summary(fixations)
    displacements = da.compute_displacements(fixations)
    revisit = ior.revisit_events(
        fixations, radius_px=config.ior_radius_px,
        min_intervening_fixations=config.ior_min_intervening_fixations,
        max_intervening_fixations=config.ior_max_intervening_fixations,
    )
    revisit_trials = ior.revisit_summary(
        revisit, results.trials,
        min_intervening_fixations=config.ior_min_intervening_fixations)
    tables.update({
        "scanpath_summary": scanpaths,
        "fixation_order_spatial_summary": order_profile,
        "saccade_displacements": displacements,
        "saccade_summary": da.saccade_summary(displacements),
        "saccade_direction_summary": da.direction_summary(displacements),
        "ior_revisit_events": revisit,
        "ior_trial_summary": revisit_trials,
    })
    results.tables.update({f"{subset}__{name}": table for name, table in tables.items()})
    if config.save_figures and config.max_scanpath_figures > 0:
        for _, trial in fixations.groupby("trial_id", sort=False):
            if len([k for k in results.figures if k.startswith(f"{subset}__scanpath__")]) >= config.max_scanpath_figures:
                break
            trial_id = trial["trial_id"].iloc[0]
            results.figures[f"{subset}__scanpath__{trial_id}"] = viz.plot_scanpath(
                trial, f"Fixation scanpath — trial {trial_id}", w, h)
    label = "all valid fixations"
    figures = {
        "density_map": viz.plot_density_map(
            results.maps[f"{subset}__all_splits__smoothed"],
            f"Spatial fixation density ({label})", w, h),
        "spatial_marginals": viz.plot_spatial_marginals(
            fixations["x"], fixations["y"], f"Fixation positions ({label})", w, h),
        "center_distance": viz.plot_histogram(
            fixations["center_dist_norm"], f"Distance from image center ({label})",
            "Normalized image-coordinate distance", config.hist_bins),
        "center_distance_bins": viz.plot_distance_bins(
            tables["center_distance_bins"], f"Spatial center bias ({label})"),
    }
    results.figures.update({f"{subset}__{name}": fig for name, fig in figures.items()})


def save_results(results: GazeResults, config: GazeAnalysisConfig) -> Path:
    out = Path(config.output_dir)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    results.trials.to_csv(out / "tables" / "trials.csv", index=False)
    results.fixations.to_csv(out / "tables" / "fixations.csv", index=False)
    for name, table in results.tables.items():
        table.to_csv(out / "tables" / f"{name}.csv", index=False)
    np.savez_compressed(out / "density_maps.npz", **results.maps)
    if config.save_figures:
        (out / "figures").mkdir(exist_ok=True)
        for name, fig in results.figures.items():
            fig.savefig(out / "figures" / f"{name}.png", dpi=150)
    with open(out / "run_config.json", "w", encoding="utf-8") as handle:
        json.dump({**asdict(config), "output_dir": str(config.output_dir)}, handle, indent=2)
    return out

def run_gaze_analysis(data_path: str | Path, config: GazeAnalysisConfig | None = None,
                      loader: Callable[[Any], list[dict[str, Any]]] | None = None) -> GazeResults:
    """Load fixation records and produce spatial summaries only."""
    config = config or GazeAnalysisConfig()
    records = (loader or fp.load_records)(data_path)
    trials, fixations = fp.records_to_dataframes(records, config.width, config.height)
    fixations = cb.add_center_distance(fixations, config.width, config.height)
    results = GazeResults(trials=trials, fixations=fixations)
    results.tables.update({
        "data__validation": fp.validate_sequences(trials, fixations),
        "data__missing_observations": pa.missing_observations(trials),
        "data__missing_summary": pa.missing_summary(trials),
        "data__image_coverage": pa.image_coverage(trials),
        "data__split_counts": trials.groupby("split", dropna=False).agg(
            n_trials=("trial_id", "size"), n_images=("image_id", "nunique")
        ).reset_index(),
    })
    _analyze_spatial(results, config)
    if config.save_outputs:
        save_results(results, config)
    return results
