"""Run the Part 2 analysis and save tables, maps and figures.

Every analysis is produced twice: with all fixations and without the initial one.
"""
from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from . import center_bias as cb
from . import displacement_analysis as da
from . import fixation_processing as fp
from . import participant_analysis as pa
from . import sequence_analysis as sa
from . import spatial_distribution as sd
from . import visualization as viz

SUBSETS = {"all": True, "excluding_initial": False}


@dataclass
class GazeAnalysisConfig:
    """Analysis parameters. `sigma_px` is a display choice, not a calibrated value."""

    output_dir: str | Path = "outputs/gaze_analysis"
    width: int = fp.IMAGE_WIDTH
    height: int = fp.IMAGE_HEIGHT
    bin_size: int = 10
    sigma_px: float = 30.0
    distance_edges: tuple[float, ...] = cb.DEFAULT_EDGES
    hist_bins: int = 50
    include_initial_displacement: bool = True
    save_outputs: bool = True
    save_figures: bool = True


@dataclass
class GazeResults:
    """Results; table, map and figure keys are '<subset>__<name>'."""

    trials: pd.DataFrame
    fixations: pd.DataFrame
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    maps: dict[str, np.ndarray] = field(default_factory=dict)
    figures: dict[str, Figure] = field(default_factory=dict)


def _analyze_subset(
    results: GazeResults, subset: str, include_initial: bool, config: GazeAnalysisConfig
) -> None:
    w, h = config.width, config.height
    fixations = fp.filter_initial(results.fixations, include_initial)
    trials = fp.recompute_trial_statistics(results.trials, fixations)

    # Excluding the initial fixation also removes the pair that starts from it.
    pairs = da.compute_displacements(fixations)
    if not config.include_initial_displacement:
        pairs = pairs[~pairs["from_initial"]].reset_index(drop=True)

    sequences = sa.trial_sequence_summary(trials, fixations)
    trial_pairs = da.trial_displacement_summary(trials, pairs)
    trial_metrics = sequences.merge(
        trial_pairs[["trial_id", "n_pairs", "mean_displacement_px",
                     "median_displacement_px", "total_path_px"]],
        on="trial_id", how="left",
    )

    participants = pa.participant_summary(trials, fixations)
    for extra in (
        cb.participant_center_bias(fixations),
        da.participant_displacement_summary(pairs),
    ):
        participants = participants.merge(extra, on="participant", how="left")

    distance_table = cb.distance_bins(
        fixations["center_dist_norm"], config.distance_edges, w, h
    )
    order_table = sa.order_summary(fixations)
    count_table = sa.count_distribution(trials)

    spatial_rows = []
    splits = [("all_splits", fixations)] + [
        (str(split), frame) for split, frame in fixations.groupby("split")
    ]
    for split, frame in splits:
        maps = sd.density_maps(
            frame["x"], frame["y"], w, h, config.bin_size, config.sigma_px
        )
        for kind, values in maps.items():
            results.maps[f"{subset}__{split}__{kind}"] = values
        spatial_rows.append({
            "split": split,
            **sd.spatial_summary(frame["x"], frame["y"], w, h, config.bin_size),
        })

    tables = {
        "spatial_summary": pd.DataFrame(spatial_rows),
        "distance_summary": cb.distance_summary(fixations),
        "distance_bins": distance_table,
        "duration_summary": sa.duration_summary(fixations),
        "count_distribution": count_table,
        "order_summary": order_table,
        "displacement_summary": da.displacement_summary(pairs),
        "trial_metrics": trial_metrics,
        "displacements": pairs,
        "participant_summary": participants,
        "participant_variability": pa.variability_summary(participants),
        "participant_image_centered": pa.image_centered_comparison(
            trial_metrics,
            ["n_fixations", "t_mean", "mean_center_dist", "mean_displacement_px"],
        ),
    }
    results.tables.update({f"{subset}__{name}": t for name, t in tables.items()})

    label = "all fixations" if include_initial else "initial fixation excluded"
    figures = {
        "density_map": viz.plot_density_map(
            results.maps[f"{subset}__all_splits__smoothed"],
            f"Smoothed fixation density ({label})", w, h,
        ),
        "spatial_marginals": viz.plot_spatial_marginals(
            fixations["x"], fixations["y"], f"Fixation positions ({label})", w, h
        ),
        "center_distance": viz.plot_histogram(
            fixations["center_dist_norm"], f"Center distance ({label})",
            "Distance / half-diagonal", config.hist_bins,
        ),
        "distance_bins": viz.plot_distance_bins(distance_table, f"Center bias ({label})"),
        "duration": viz.plot_histogram(
            fixations["t"], f"T distribution ({label})",
            "T (units unverified)", config.hist_bins,
        ),
        "fixation_count": viz.plot_count_distribution(
            count_table, f"Fixation counts ({label})"
        ),
        "order_profile": viz.plot_order_profile(order_table, f"Sequence profile ({label})"),
        "displacement": viz.plot_histogram(
            pairs["displacement_px"], f"Consecutive displacement ({label})",
            "Displacement (pixels)", config.hist_bins,
        ),
    }
    for metric, ylabel in (
        ("mean_fixations", "Fixations per trial"),
        ("mean_center_dist", "Distance / half-diagonal"),
        ("mean_t", "T (units unverified)"),
        ("mean_displacement_px", "Displacement (pixels)"),
    ):
        figures[f"participant_{metric}"] = viz.plot_participant_comparison(
            participants, metric, f"{metric} ({label})", ylabel
        )
    results.figures.update({f"{subset}__{name}": f for name, f in figures.items()})


def save_results(results: GazeResults, config: GazeAnalysisConfig) -> Path:
    """Write CSV tables, compressed maps, PNG figures and the run parameters."""
    out = Path(config.output_dir)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    results.trials.to_csv(out / "tables" / "trials.csv", index=False)
    results.fixations.to_csv(out / "tables" / "fixations.csv", index=False)
    for name, table in results.tables.items():
        table.to_csv(out / "tables" / f"{name}.csv", index=False)
    np.savez_compressed(out / "density_maps.npz", **results.maps)
    if config.save_figures:
        (out / "figures").mkdir(exist_ok=True)
        for name, figure in results.figures.items():
            figure.savefig(out / "figures" / f"{name}.png", dpi=150)
    parameters = {**asdict(config), "output_dir": str(config.output_dir)}
    with open(out / "run_config.json", "w", encoding="utf-8") as handle:
        json.dump(parameters, handle, indent=2)
    return out


def run_gaze_analysis(
    data_path: str | Path,
    config: GazeAnalysisConfig | None = None,
    loader: Callable[[Any], list[dict[str, Any]]] | None = None,
) -> GazeResults:
    """Load records once, run all analyses and optionally save them.

    `loader` takes `data_path` and returns the list of raw record dicts.
    """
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
    for subset, include_initial in SUBSETS.items():
        _analyze_subset(results, subset, include_initial, config)

    if config.save_outputs:
        save_results(results, config)
    return results
