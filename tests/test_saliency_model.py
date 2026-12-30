import numpy as np

from src.image_features.feature_maps import FeatureMap
from src.image_features.family_integration import FamilyMapResult
from src.image_features.saliency_model import (
    build_equal_weight_saliency_map, _design_for_image, _metrics,
    _fixation_density, group_fixations_by_image,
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
    result = _metrics(pred, density, positive)
    assert set(result) == {"nss", "auc", "cc", "information_gain"}
    assert result["auc"] == 1.0


def test_grouped_evaluation_runs_with_image_level_splits(monkeypatch):
    import pandas as pd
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
        config=sm.EvaluationConfig(n_splits=3, density_sigma_cells=0.5),
        families=("gabor",),
    )
    assert not scores.empty
    assert set(scores.image_id).issubset({f"im{i}.jpg" for i in range(6)})
    assert "integrated_equal_weight" in set(summary.model)
    assert "spatial_only" in set(summary.model)
    assert "learned_features_plus_spatial" in set(summary.model)


def test_grouped_fixation_lookup_matches_dataframe_scan():
    import pandas as pd

    fixations = pd.DataFrame({
        "image_id": ["a.jpg", "a.jpg", "b.jpg", "b.jpg", "b.jpg"],
        "x": [1.0, 6.0, 2.0, 2.5, 7.0],
        "y": [1.0, 6.0, 3.0, 3.5, 7.0],
    })
    template = FeatureMap("template", np.zeros((2, 2), dtype=np.float32), 8, 8, 4)
    grouped = group_fixations_by_image(fixations)
    for image_id in ("a.jpg", "b.jpg", "missing.jpg"):
        np.testing.assert_array_equal(
            _fixation_density(fixations, image_id, template, 0.5),
            _fixation_density(grouped, image_id, template, 0.5),
        )
