"""Part 2 tests on small synthetic data."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.gaze_analysis import center_bias as cb
from src.gaze_analysis import displacement_analysis as da
from src.gaze_analysis import fixation_processing as fp
from src.gaze_analysis import participant_analysis as pa
from src.gaze_analysis import sequence_analysis as sa
from src.gaze_analysis import spatial_distribution as sd
from src.gaze_analysis.gaze_analysis_pipeline import (
    GazeAnalysisConfig,
    run_gaze_analysis,
)


def _record(subject, name, x, y, split="train"):
    return {
        "subject": subject, "name": name, "split": split, "condition": "freeview",
        "X": x, "Y": y, "T": [100 * (i + 1) for i in range(len(x))], "length": len(x),
    }


@pytest.fixture
def records():
    return [
        _record(1, "a.jpg", [50, 53, 53], [50, 54, 64]),
        _record(2, "a.jpg", [50, 80], [50, 90]),
        _record(1, "b.jpg", [50], [50], split="valid"),
    ]


@pytest.fixture
def tables(records):
    trials, fixations = fp.records_to_dataframes(records, 100, 100)
    return trials, cb.add_center_distance(fixations, 100, 100)


def test_dataframe_construction(tables):
    trials, fixations = tables
    assert len(trials) == 3
    assert len(fixations) == 6
    assert trials["n_fixations"].tolist() == [3, 2, 1]
    assert trials["t_sum"].tolist() == [600, 300, 100]
    assert trials["arrays_consistent"].all()
    assert fixations["fix_index"].tolist() == [0, 1, 2, 0, 1, 0]


def test_invalid_observations_are_preserved():
    record = _record(1, "a.jpg", [50, 500, "bad"], [50, 50, 50])
    record["T"] = [100]
    trials, fixations = fp.records_to_dataframes([record], 100, 100)
    assert len(fixations) == 3
    assert fixations["in_bounds"].tolist() == [True, False, False]
    assert not trials.loc[0, "arrays_consistent"]
    assert trials.loc[0, "n_invalid_coords"] == 2


def test_missing_key_raises():
    with pytest.raises(ValueError):
        fp.records_to_dataframes([{"subject": 1}])


def test_center_distance(tables):
    _, fixations = tables
    assert fixations["center_dist_px"].iloc[[0, 1, 4]].tolist() == pytest.approx([0, 5, 50])
    assert fixations["center_dist_norm"].iloc[4] == pytest.approx(50 / np.hypot(50, 50))
    bins = cb.distance_bins(fixations["center_dist_norm"], width=100, height=100)
    assert bins["count"].sum() == 6
    assert bins["area_fraction"].sum() == pytest.approx(1)


def test_density_maps():
    maps = sd.density_maps([0, 100, 50, 200], [0, 100, 50, 50], 100, 100, 10, 20)
    assert maps["count"].shape == (10, 10)
    assert maps["count"].sum() == 3
    assert maps["density"].sum() == pytest.approx(1)
    assert maps["smoothed"].sum() == pytest.approx(1)
    assert sd.density_maps([], [], 100, 100)["smoothed"].sum() == 0
    with pytest.raises(ValueError):
        sd.count_map([1], [1], 100, 100, bin_size=30)


def test_sequence_ordering(tables):
    trials, fixations = tables
    shuffled = fixations.sample(frac=1, random_state=0)
    summary = sa.trial_sequence_summary(trials, shuffled)
    assert summary.loc[0, "first_y"] == 50
    assert summary.loc[0, "last_y"] == 64
    assert sa.order_summary(shuffled)["n_trials"].tolist() == [3, 2, 1]


def test_displacement(tables):
    trials, fixations = tables
    pairs = da.compute_displacements(fixations)
    assert pairs["displacement_px"].tolist() == pytest.approx([5, 10, 50])
    summary = da.trial_displacement_summary(trials, pairs)
    assert summary["n_pairs"].tolist() == [2, 1, 0]
    assert np.isnan(summary.loc[2, "total_path_px"])


def test_participant_summaries(tables):
    trials, fixations = tables
    summary = pa.participant_summary(trials, fixations).set_index("participant")
    assert summary.loc[1, "n_trials"] == 2
    assert summary.loc[1, "mean_fixations"] == 2
    missing = pa.missing_observations(trials)
    assert missing[["participant", "image_id"]].values.tolist() == [[2, "b.jpg"]]
    compared = pa.image_centered_comparison(trials, ["n_fixations"])
    assert compared["n_fixations_deviation"].tolist() == pytest.approx([0.25, -0.5])


def test_pipeline_outputs(records, tmp_path):
    config = GazeAnalysisConfig(
        output_dir=tmp_path, width=100, height=100, sigma_px=10
    )
    results = run_gaze_analysis("unused", config, loader=lambda _: records)
    assert len(results.fixations) == 6
    assert results.tables["excluding_initial__trial_metrics"].shape[0] == 3
    assert results.tables["excluding_initial__duration_summary"]["n"].iloc[0] == 3
    assert (tmp_path / "tables" / "all__participant_summary.csv").is_file()
    assert (tmp_path / "figures" / "all__density_map.png").is_file()
    assert (tmp_path / "density_maps.npz").is_file()
    assert (tmp_path / "run_config.json").is_file()
