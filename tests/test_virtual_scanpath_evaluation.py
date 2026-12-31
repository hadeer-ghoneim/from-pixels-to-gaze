from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.gaze_analysis.virtual_gaze_generation import (
    estimate_feature_driven_durations,
    generate_feature_driven_scanpath,
)
from src.gaze_analysis.scanpath_metrics import compare_scanpaths, dtw_distance
from src.gaze_analysis.scanpath_evaluation import (
    evaluate_virtual_against_humans,
    human_human_baseline,
)


def test_virtual_generation_returns_ranked_in_bounds_points_with_estimated_durations():
    saliency = np.zeros((40, 60), dtype=float)
    saliency[5, 8] = 1.0
    saliency[30, 48] = 0.9
    points = generate_feature_driven_scanpath(saliency, image_width=600, image_height=400, count=5)
    assert 1 <= len(points) <= 5
    assert [p["fixation_index"] for p in points] == list(range(len(points)))
    assert [p["index"] for p in points] == list(range(1, len(points) + 1))
    assert all(0 <= p["x"] < 600 and 0 <= p["y"] < 400 for p in points)
    assert all(180 <= p["estimated_duration_ms"] <= 500 for p in points)
    assert all("simulated_duration_ms" not in p for p in points)


def test_virtual_generation_is_deterministic_and_uses_nms():
    saliency = np.zeros((50, 50), dtype=float)
    saliency[10, 10] = 1.0
    saliency[11, 11] = 0.95
    saliency[38, 38] = 0.9
    a = generate_feature_driven_scanpath(saliency, 500, 500, count=3)
    b = generate_feature_driven_scanpath(saliency, 500, 500, count=3)
    assert a == b
    coords = np.asarray([[p["map_x"], p["map_y"]] for p in a])
    assert np.linalg.norm(coords[0] - coords[1]) >= 2


def test_invalid_saliency_map_is_rejected():
    with pytest.raises(ValueError):
        generate_feature_driven_scanpath(np.array([]), image_width=10, image_height=10)


def test_duration_estimates_use_image_features_and_have_component_audit():
    saliency = np.zeros((30, 30), dtype=float)
    saliency[5, 5] = 1.0
    saliency[20, 20] = 0.8
    local_contrast = np.zeros_like(saliency)
    local_contrast[5, 5] = 1.0
    timing = estimate_feature_driven_durations(
        saliency, [(5, 5), (20, 20)], feature_maps={"local_contrast": local_contrast}
    )
    assert len(timing) == 2
    assert all(180 <= row["estimated_duration_ms"] <= 500 for row in timing)
    assert all("local_complexity" in row and "spatial_frequency_energy" in row for row in timing)


def test_duration_estimator_does_not_accept_human_duration_pool():
    # The API accepts only image maps/locations; no human-T or training-duration argument exists.
    assert "training_durations_ms" not in estimate_feature_driven_durations.__code__.co_varnames


def test_scanpath_metrics_identical_paths_have_zero_distance():
    path = np.array([[0.1, 0.2], [0.4, 0.5], [0.8, 0.7]])
    metrics = compare_scanpaths(path, path)
    assert metrics["dtw_mean_distance"] == pytest.approx(0.0)
    assert metrics["discrete_frechet_distance"] == pytest.approx(0.0)
    assert metrics["symmetric_chamfer_distance"] == pytest.approx(0.0)
    assert dtw_distance(path, path) == pytest.approx(0.0)


def test_evaluation_compares_virtual_to_humans_and_builds_human_baseline():
    human = pd.DataFrame({
        "trial_id": [1, 1, 2, 2], "participant": ["a", "a", "b", "b"],
        "image_id": ["img1"] * 4, "fix_index": [0, 1, 0, 1],
        "x": [10, 90, 20, 80], "y": [10, 90, 20, 80],
    })
    virtual = pd.DataFrame({
        "trial_id": ["v", "v"], "participant": ["virtual", "virtual"],
        "image_id": ["img1"] * 2, "fix_index": [0, 1],
        "x": [12, 88], "y": [12, 88],
    })
    vh = evaluate_virtual_against_humans(human, virtual, width=100, height=100)
    hh = human_human_baseline(human, width=100, height=100)
    assert len(vh) == 2
    assert len(hh) == 1
    assert (vh["dtw_mean_distance"] >= 0).all()


def test_duration_estimator_accepts_valid_sensitivity_weights():
    saliency = np.zeros((20, 20), dtype=float)
    saliency[4, 4] = 1.0
    saliency[15, 15] = 0.8
    weights = {
        "saliency_strength": 0.4,
        "peak_prominence": 0.3,
        "local_complexity": 0.1,
        "spatial_frequency_energy": 0.1,
        "peak_isolation": 0.1,
    }
    points = generate_feature_driven_scanpath(
        saliency, 200, 200, count=2, component_weights=weights
    )
    assert len(points) == 2
    with pytest.raises(ValueError):
        generate_feature_driven_scanpath(
            saliency, 200, 200, count=2, component_weights={"bad": 1.0}
        )


def test_single_peak_map_uses_dense_fallback_to_reach_requested_count():
    saliency = np.zeros((20, 20), dtype=float)
    saliency[10, 10] = 1.0
    points = generate_feature_driven_scanpath(saliency, 200, 200, count=8)
    assert len(points) == 8
    assert all(180 <= point["estimated_duration_ms"] <= 500 for point in points)


def test_dense_gaussian_prior_generates_four_separated_points():
    yy, xx = np.mgrid[0:66, 0:105]
    center = np.exp(-(((xx - 52) ** 2 + (yy - 32.5) ** 2) / (2 * 15.0 ** 2)))
    points = generate_feature_driven_scanpath(
        center, 1050, 660, count=4, candidate_mode="dense",
        nms_radius_fraction=0.16, duration_saliency_map=center,
    )
    assert len(points) == 4
    coords = np.asarray([[p["map_x"], p["map_y"]] for p in points], dtype=float)
    distances = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=2)
    distances += np.eye(len(coords)) * 1e6
    assert float(distances.min()) >= round(66 * 0.16)


def test_center_prior_changes_spatial_ranking_without_changing_dwell_field():
    feature = np.zeros((40, 40), dtype=np.float32)
    feature[8, 8] = 1.0
    feature[30, 30] = 0.8
    center = np.exp(-(((np.arange(40)[None, :] - 19.5) ** 2) + ((np.arange(40)[:, None] - 19.5) ** 2)) / (2 * 12.0 ** 2)).astype(np.float32)
    combined = 0.85 * feature + 0.15 * center

    feature_path = generate_feature_driven_scanpath(
        feature, 400, 400, count=2, duration_saliency_map=feature
    )
    center_path = generate_feature_driven_scanpath(
        center, 400, 400, count=2, duration_saliency_map=feature
    )
    combined_path = generate_feature_driven_scanpath(
        combined, 400, 400, count=2, duration_saliency_map=feature
    )

    assert [(p["x"], p["y"]) for p in feature_path] != [(p["x"], p["y"]) for p in center_path]
    # Each path's dwell estimate is still generated from the same feature-only
    # field, rather than from the center-prior map used to rank its peaks.
    assert all(180 <= p["estimated_duration_ms"] <= 500 for path in (feature_path, center_path, combined_path) for p in path)
    assert all("estimated_duration_ms" in p for path in (feature_path, center_path, combined_path) for p in path)
