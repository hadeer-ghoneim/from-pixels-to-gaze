"""Part 2 tests on small synthetic data."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.gaze_analysis import center_bias as cb
from src.gaze_analysis import fixation_processing as fp
from src.gaze_analysis import participant_analysis as pa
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
    assert trials["arrays_consistent"].all()
    assert fixations["fix_index"].tolist() == [0, 1, 2, 0, 1, 0]


def test_invalid_observations_are_preserved():
    record = _record(1, "a.jpg", [50, 500, "bad"], [50, 50, 50])
    record["Y"] = [50, 50]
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






def test_participant_summaries(tables):
    trials, fixations = tables
    summary = pa.participant_summary(trials, fixations).set_index("participant")
    assert summary.loc[1, "n_trials"] == 2
    assert summary.loc[1, "mean_fixations"] == 2
    missing = pa.missing_observations(trials)
    assert missing[["participant", "image_id"]].values.tolist() == [[2, "b.jpg"]]
    compared = pa.image_centered_comparison(trials, ["n_fixations"])
    assert compared["n_fixations_deviation"].tolist() == pytest.approx([0.25, -0.5])




# ===========================================================================
# Time semantics, durations, image-level analysis
# ===========================================================================
import pandas as pd  # noqa: E402

from src.gaze_analysis import image_analysis as ia  # noqa: E402
from src.gaze_analysis import visualization as gviz  # noqa: E402








def test_image_summary_keeps_missing_observations_missing():
    table = pd.DataFrame({
        "participant": [1, 2, 3, 1, 2], "image_id": ["a", "a", "a", "b", "b"],
        "metric": [2.0, 4.0, np.nan, 10.0, 20.0]})
    summary = ia.image_summary(table, ["metric"]).set_index("image_id")
    assert summary.loc["a", "n_participants"] == 3 and summary.loc["b", "n_participants"] == 2
    assert summary.loc["b", "n_missing_participants"] == 1  # participant 3 never saw image b
    assert summary.loc["a", "metric_n_observed"] == 2  # the NaN is not an observation
    assert summary.loc["a", "metric_mean"] == pytest.approx(3.0)  # not pulled toward zero
    matrix = ia.image_participant_matrix(table, "metric")
    assert np.isnan(matrix.loc["b", 3]) and matrix.shape == (2, 3)


def test_variance_components_match_classical_anova_when_balanced():
    rng = np.random.default_rng(0)
    n_img, n_par = 30, 6
    y = 5 + rng.normal(0, 2, (n_img, 1)) + rng.normal(0, 1, (1, n_par)) + rng.normal(0, 0.5, (n_img, n_par))
    table = pd.DataFrame({"image_id": np.repeat(np.arange(n_img), n_par),
                          "participant": np.tile(np.arange(n_par), n_img), "m": y.ravel()})
    got = ia.variance_components(table, "m").set_index("component")["variance"]
    grand = y.mean()
    ms_img = n_par * ((y.mean(1) - grand) ** 2).sum() / (n_img - 1)
    ms_par = n_img * ((y.mean(0) - grand) ** 2).sum() / (n_par - 1)
    resid = y - y.mean(1, keepdims=True) - y.mean(0, keepdims=True) + grand
    ms_res = (resid ** 2).sum() / ((n_img - 1) * (n_par - 1))
    assert got["residual"] == pytest.approx(ms_res, rel=1e-8)
    assert got["image"] == pytest.approx(max((ms_img - ms_res) / n_par, 0), rel=1e-6)
    assert got["participant"] == pytest.approx(max((ms_par - ms_res) / n_img, 0), rel=1e-6)
    shares = ia.variance_components(table, "m")["share"]
    assert shares.sum() == pytest.approx(1.0)


def test_variance_components_recover_known_variances_with_missing_cells():
    rng = np.random.default_rng(1)
    n_img, n_par = 1500, 10
    y = 3 + rng.normal(0, 2, (n_img, 1)) + rng.normal(0, 1, (1, n_par)) + rng.normal(0, 0.5, (n_img, n_par))
    table = pd.DataFrame({"image_id": np.repeat(np.arange(n_img), n_par),
                          "participant": np.tile(np.arange(n_par), n_img), "m": y.ravel()})
    table = table.drop(table.sample(frac=0.1, random_state=0).index)  # ~10% unobserved cells
    comp = ia.variance_components(table, "m").set_index("component")
    assert comp.loc["image", "variance"] == pytest.approx(4.0, rel=0.15)
    assert comp.loc["residual", "variance"] == pytest.approx(0.25, rel=0.1)
    assert comp.loc["participant", "variance"] > 0.2
    assert comp.loc["image", "n_observations"] == len(table)


def test_variance_components_edge_cases():
    one = pd.DataFrame({"image_id": ["a", "b"], "participant": [1, 1], "m": [1.0, 2.0]})
    assert ia.variance_components(one, "m")["variance"].isna().all()
    with_nan = pd.DataFrame({"image_id": list("aabb"), "participant": [1, 2, 1, 2], "m": [1, np.nan, 3, 4.0]})
    assert ia.variance_components(with_nan, "m")["n_dropped_nan"].iloc[0] == 1






def test_pipeline_keeps_spatial_sequence_analyses_but_no_time_or_angle(records, tmp_path):
    config = GazeAnalysisConfig(
        output_dir=tmp_path / "spatial_results", width=100, height=100,
        bin_size=10, sigma_px=2, save_outputs=False, save_figures=False,
    )
    result = run_gaze_analysis("unused.json", config, loader=lambda _: records)
    for key in (
        "all__spatial_summary", "all__center_distance_summary",
        "all__scanpath_summary", "all__fixation_order_spatial_summary",
        "all__saccade_displacements", "all__saccade_summary",
        "all__ior_revisit_events", "all__ior_trial_summary",
    ):
        assert key in result.tables
    all_keys = [*result.tables, *result.figures, *result.maps]
    assert not any("temporal" in key.lower() or "duration" in key.lower() for key in all_keys)
    assert not any("visual_angle" in key.lower() or "degrees_visual" in key.lower() for key in all_keys)
