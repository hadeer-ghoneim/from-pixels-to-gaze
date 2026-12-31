import numpy as np
import pandas as pd
import pytest

from src.image_features.feature_maps import FeatureMap
from src.image_features.family_integration import FamilyMapResult
from src.image_features.saliency_model import (
    build_equal_weight_saliency_map,
    build_gaussian_center_prior,
    combine_feature_map_with_center_prior,
    _design_for_image,
    _metrics,
    _fixation_density,
    _fixation_cell_indices,
    _paired_bootstrap_comparisons,
    group_fixations_by_image,
)


def _result(name, values):
    fmap = FeatureMap(name, np.asarray(values, dtype=np.float32), 8, 8, 4)
    return FamilyMapResult(name, fmap, {name: fmap}, {"component_count": 1})


def test_equal_weight_integrates_families_once_each():
    result = build_equal_weight_saliency_map({
        "a": _result("a", [[0, 1], [0, 1]]),
        "b": _result("b", [[1, 0], [1, 0]]),
    })
    np.testing.assert_allclose(result.data, 0.5)


def test_equal_weight_ignores_nan_at_pixel():
    result = build_equal_weight_saliency_map({
        "a": _result("a", [[np.nan, 1], [0, 1]]),
        "b": _result("b", [[1, 0], [1, 0]]),
    })
    np.testing.assert_allclose(result.data, [[1, 0.5], [0.5, 0.5]])


def test_spatial_design_works_without_image_families():
    family_maps = {"a": _result("a", [[0, 1], [0, 1]])}
    x, names, _ = _design_for_image(family_maps, [], True)
    assert x.shape == (4, 3)
    assert names == ["x_norm", "y_norm", "center_dist_norm"]


def test_metrics_returns_expected_keys():
    pred = np.array([[0, 1], [0, 1]], dtype=float)
    density = np.array([[0.1, 0.4], [0.1, 0.4]], dtype=float)
    positive = np.array([[False, True], [False, True]])
    result = _metrics(pred, density, positive, np.array([1, 3]))
    assert set(result) == {"nss", "auc", "cc", "information_gain"}
    assert result["auc"] == 1.0


def test_nss_counts_repeated_fixation_events():
    pred = np.array([[0.0, 1.0], [2.0, 3.0]])
    density = np.array([[0.5, 0.0], [0.0, 0.5]])
    positive = density > 0

    # Two fixation events land in cell 0; one lands in cell 3.
    repeated = _metrics(pred, density, positive, np.array([0, 0, 3]))
    unique_cells = _metrics(pred, density, positive, np.array([0, 3]))
    assert repeated["nss"] != unique_cells["nss"]
    assert repeated["nss"] < unique_cells["nss"]


def test_fixation_cell_indices_preserve_repeated_events():
    fixations = pd.DataFrame({
        "image_id": ["a.jpg", "a.jpg", "a.jpg"],
        "x": [1.0, 2.0, 7.0],
        "y": [1.0, 2.0, 7.0],
    })
    template = FeatureMap(
        "template", np.zeros((2, 2), dtype=np.float32), 8, 8, 4
    )
    indices = _fixation_cell_indices(fixations, "a.jpg", template)
    np.testing.assert_array_equal(indices, [0, 0, 3])


def test_grouped_evaluation_runs_with_image_level_splits(monkeypatch):
    import src.image_features.saliency_model as sm

    def fake_build_family_maps(store, image_name, target_stride, families):
        values = np.array([[0.0, 1.0], [0.2, 0.8]], dtype=np.float32)
        fmap = FeatureMap("family", values, 8, 8, 4)
        return {"gabor": FamilyMapResult("gabor", fmap, {"gabor": fmap}, {})}

    monkeypatch.setattr(sm, "build_family_maps", fake_build_family_maps)
    rows = []
    for i in range(6):
        rows.extend([
            {"image_id": f"im{i}.jpg", "x": 1.0, "y": 1.0},
            {"image_id": f"im{i}.jpg", "x": 7.0, "y": 7.0},
        ])
    fixations = pd.DataFrame(rows)
    scores, summary = sm.evaluate_grouped_models(
        object(), fixations, [f"im{i}.jpg" for i in range(6)],
        config=sm.EvaluationConfig(
            n_splits=3, density_sigma_cells=0.5, bootstrap_samples=50
        ),
        families=("gabor",),
    )
    assert not scores.empty
    assert set(scores.image_id).issubset({f"im{i}.jpg" for i in range(6)})
    assert "integrated_equal_weight" in set(summary.model)
    assert "center_bias_only" in set(summary.model)
    assert not any("learned" in str(name).lower() for name in summary.model)


def test_grouped_fixation_lookup_matches_dataframe_scan():
    fixations = pd.DataFrame({
        "image_id": ["a.jpg", "a.jpg", "b.jpg", "b.jpg", "b.jpg"],
        "x": [1.0, 6.0, 2.0, 2.5, 7.0],
        "y": [1.0, 6.0, 3.0, 3.5, 7.0],
    })
    template = FeatureMap(
        "template", np.zeros((2, 2), dtype=np.float32), 8, 8, 4
    )
    grouped = group_fixations_by_image(fixations)
    for image_id in ("a.jpg", "b.jpg", "missing.jpg"):
        np.testing.assert_array_equal(
            _fixation_density(fixations, image_id, template, 0.5),
            _fixation_density(grouped, image_id, template, 0.5),
        )


def test_paired_bootstrap_uses_same_images_for_model_difference():
    scores = pd.DataFrame([
        {"image_id": "a", "model": "spatial_only", "nss": 0.1},
        {"image_id": "b", "model": "spatial_only", "nss": 0.2},
        {"image_id": "c", "model": "spatial_only", "nss": 0.3},
        {"image_id": "a", "model": "features", "nss": 0.3},
        {"image_id": "b", "model": "features", "nss": 0.4},
        {"image_id": "c", "model": "features", "nss": 0.5},
    ])
    result = _paired_bootstrap_comparisons(
        scores, baseline_model="spatial_only", metrics=("nss",),
        n_bootstrap=200, seed=7,
    )
    row = result.iloc[0]
    assert row["model"] == "features"
    assert row["baseline"] == "spatial_only"
    assert row["n_images"] == 3
    np.testing.assert_allclose(row["difference"], 0.2)
    np.testing.assert_allclose(row["ci95_low"], 0.2)
    np.testing.assert_allclose(row["ci95_high"], 0.2)


def test_gaussian_center_prior_peaks_at_image_center():
    template = FeatureMap("template", np.zeros((5, 7), dtype=np.float32), 70, 50, 10)
    prior = build_gaussian_center_prior(template)
    y, x = np.unravel_index(np.argmax(prior.data), prior.data.shape)
    assert (x, y) == (3, 2)
    assert prior.data[2, 3] == 1.0
    assert prior.data[2, 3] > prior.data[0, 0]


def test_combined_map_uses_fixed_feature_and_center_contributions():
    feature = _result("features", [[0.0, 1.0], [0.0, 1.0]]).primary
    center = FeatureMap("center", np.array([[1.0, 0.0], [1.0, 0.0]], dtype=np.float32), 8, 8, 4)
    combined = combine_feature_map_with_center_prior(feature, center, center_weight=0.2)
    np.testing.assert_allclose(combined.data, [[0.2, 0.8], [0.2, 0.8]])


def test_center_prior_weight_is_validated():
    template = FeatureMap("template", np.zeros((2, 2), dtype=np.float32), 8, 8, 4)
    prior = build_gaussian_center_prior(template)
    with pytest.raises(ValueError):
        combine_feature_map_with_center_prior(template, prior, center_weight=1.1)
