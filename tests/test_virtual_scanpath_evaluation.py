from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.gaze_analysis.virtual_gaze_generation import (
    generate_virtual_fixations,
    sample_durations_from_training,
)
from src.gaze_analysis.scanpath_metrics import compare_scanpaths, dtw_distance
from src.gaze_analysis.scanpath_evaluation import (
    evaluate_virtual_against_humans,
    human_human_baseline,
)


def test_virtual_generation_returns_ordered_in_bounds_points():
    saliency = np.zeros((20, 30), dtype=float)
    saliency[4, 5] = 1.0
    saliency[15, 23] = 0.9
    points = generate_virtual_fixations(saliency, image_width=300, image_height=200, count=5)
    assert len(points) == 5
    assert [p["fix_index"] for p in points] == list(range(5))
    assert all(0 <= p["x"] < 300 and 0 <= p["y"] < 200 for p in points)
    assert all(0 <= p["x_norm"] <= 1 and 0 <= p["y_norm"] <= 1 for p in points)
    assert all("duration_ms" not in p for p in points)


def test_virtual_generation_rejects_invalid_map():
    with pytest.raises(ValueError):
        generate_virtual_fixations(np.array([]), image_width=10, image_height=10)


def test_training_duration_sampling_respects_five_second_window():
    timing = sample_durations_from_training([100, 200, 300], n_fixations=30, total_window_ms=5000, random_state=1)
    assert timing[0]["start_ms"] == 0
    assert timing[-1]["end_ms"] == 5000
    assert all(row["duration_ms"] > 0 for row in timing)
    assert all(a["end_ms"] == b["start_ms"] for a, b in zip(timing, timing[1:]))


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
