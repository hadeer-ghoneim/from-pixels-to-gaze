import numpy as np
import pytest

from src.image_features.feature_maps import FeatureMap
from src.image_features.family_integration import (
    aggregate_feature_channels,
    align_feature_map,
    build_family_map,
    normalize_feature_map,
)


def fmap(name, data, stride=1, width=None, height=None):
    data = np.asarray(data, dtype=np.float32)
    height = height or data.shape[-2] * stride
    width = width or data.shape[-1] * stride
    return FeatureMap(name, data, width, height, stride)


def test_normalization_is_per_channel_and_constant_channel_becomes_zero():
    data = np.stack([np.arange(16).reshape(4, 4), np.full((4, 4), 7)])
    result = normalize_feature_map(fmap("stack", data))
    assert result.data.shape == (2, 4, 4)
    assert result.data[0].min() == 0
    assert result.data[0].max() == 1
    assert np.all(result.data[1] == 0)


def test_normalization_preserves_invalid_values_and_all_invalid_channel():
    data = np.array([[[0, 1], [np.nan, 3]], [[np.nan, np.nan], [np.nan, np.nan]]])
    result = normalize_feature_map(fmap("x", data))
    assert np.isnan(result.data[0, 1, 0])
    assert np.isnan(result.data[1]).all()


def test_invalid_percentiles_raise():
    with pytest.raises(ValueError):
        normalize_feature_map(fmap("x", np.ones((2, 2))), (99, 1))


def test_alignment_uses_image_coordinates_and_target_grid():
    source = fmap("coarse", np.array([[0, 2], [4, 6]]), stride=2, width=4, height=4)
    aligned = align_feature_map(source, 1)
    assert aligned.data.shape == (4, 4)
    # Target cell centers match the source's interpolation coordinates.
    assert aligned.data[0, 0] == pytest.approx(0)
    assert aligned.data[1, 1] == pytest.approx(1.5)
    assert aligned.data[-1, -1] == pytest.approx(6)


def test_alignment_handles_partial_edge_cells():
    source = fmap("source", np.arange(6).reshape(2, 3), stride=2, width=5, height=3)
    aligned = align_feature_map(source, 2)
    assert aligned.data.shape == (2, 3)
    assert np.isfinite(aligned.data).all()


def test_aggregation_gives_each_component_one_vote_after_normalization():
    a = fmap("small", np.array([[0, 1], [2, 3]]))
    b = fmap("large", np.array([[0, 100], [200, 300]]))
    result = aggregate_feature_channels({"a": a, "b": b})
    assert np.allclose(result.primary.data, normalize_feature_map(a).data * 0.5
                        + normalize_feature_map(b).data * 0.5)
    assert result.metadata["component_count"] == 2


def test_nan_components_are_ignored_pixelwise():
    a = fmap("a", np.array([[0, np.nan], [1, 1]]))
    b = fmap("b", np.array([[1, 1], [np.nan, 1]]))
    result = aggregate_feature_channels({"a": a, "b": b})
    assert np.isfinite(result.primary.data).all()
    assert result.primary.data[0, 1] == pytest.approx(0.0)  # constant valid channel normalizes to zero


def test_all_invalid_pixel_remains_nan():
    a = fmap("a", np.array([[np.nan, 1], [1, 1]]))
    b = fmap("b", np.array([[np.nan, 1], [1, 1]]))
    result = aggregate_feature_channels({"a": a, "b": b})
    assert np.isnan(result.primary.data[0, 0])


def test_signed_color_channels_are_split_not_cancelled():
    maps = {
        "color_chroma": fmap("color_chroma", np.array([[0, 1], [2, 3]])),
        "color_contrast": fmap("color_contrast", np.array([[3, 2], [1, 0]])),
        "color_rg": fmap("color_rg", np.array([[-2, -1], [1, 2]])),
        "color_by": fmap("color_by", np.array([[2, 1], [-1, -2]])),
    }
    result = build_family_map("color", maps)
    assert "color_rg_positive" in result.components
    assert "color_rg_negative" in result.components
    assert result.components["color_rg_positive"].data[0, 0] == 0
    assert result.components["color_rg_negative"].data[0, 0] == pytest.approx(1.0)  # normalized
    assert np.isfinite(result.primary.data).all()


def test_luminance_deviation_keeps_positive_and_negative_parts_separate():
    lum = fmap("luminance", np.array([[0, 1], [2, 3]]))
    local = fmap("local_mean_luminance", np.full((2, 2), 1.5))
    result = build_family_map("luminance", {"luminance": lum,
                                              "local_mean_luminance": local})
    assert "luminance_deviation_positive" in result.components
    assert "luminance_deviation_negative" in result.components
    assert "luminance_absolute" not in result.components


def test_build_family_map_is_deterministic_and_does_not_mutate_inputs():
    original = np.arange(16, dtype=np.float32).reshape(4, 4)
    source = fmap("grad_magnitude", original.copy())
    before = source.data.copy()
    first = build_family_map("gradients", {"grad_magnitude": source})
    second = build_family_map("gradients", {"grad_magnitude": source})
    assert np.array_equal(first.primary.data, second.primary.data, equal_nan=True)
    assert np.array_equal(source.data, before)


def test_global_fft_is_not_treated_as_a_spatial_family():
    with pytest.raises(ValueError, match="Unsupported"):
        build_family_map("fft", {})


def test_center_surround_scale_stack_is_split_into_individual_components():
    dog = fmap("dog_abs", np.stack([
        np.array([[0, 1], [2, 3]]),
        np.array([[3, 2], [1, 0]]),
    ]))
    result = build_family_map("center_surround", {"dog_abs": dog})
    assert set(result.components) == {
        "center_surround_absolute_dog_0", "center_surround_absolute_dog_1"
    }
    assert result.primary.data.ndim == 2


def test_aggregate_rejects_unsplit_multichannel_components():
    stacked = fmap("stack", np.ones((2, 2, 2)))
    with pytest.raises(ValueError, match="2-D spatial map"):
        aggregate_feature_channels({"stack": stacked})


def test_all_spatial_families_produce_single_2d_candidate_maps():
    base = np.arange(16, dtype=np.float32).reshape(4, 4)
    maps = {
        "luminance": fmap("luminance", base),
        "local_mean_luminance": fmap("local_mean_luminance", np.stack([base, base + 1])),
        "local_contrast": fmap("local_contrast", np.stack([base, base[::-1]])),
        "gabor_aggregate_energy": fmap("gabor_aggregate_energy", base),
        "grad_magnitude": fmap("grad_magnitude", base),
        "color_chroma": fmap("color_chroma", base),
        "color_contrast": fmap("color_contrast", base[::-1]),
        "color_rg": fmap("color_rg", base - 8),
        "color_by": fmap("color_by", 8 - base),
        "dog_abs": fmap("dog_abs", np.stack([base, base[::-1]])),
        "oc_l1": fmap("oc_l1", np.stack([base / 16, base[::-1] / 16])),
        "local_fft_band_rms": fmap("local_fft_band_rms", np.stack([
            np.stack([base, base + 1, base + 2]),
            np.stack([base + 3, base + 4, base + 5]),
        ])),
    }
    families = (
        "luminance", "local_contrast", "gabor", "gradients", "color",
        "center_surround", "orientation_contrast", "local_fft",
    )
    results = {name: build_family_map(name, maps, target_stride=1) for name in families}
    assert all(result.primary.data.ndim == 2 for result in results.values())
    assert all(result.primary.data.shape == (4, 4) for result in results.values())


def test_color_family_splits_per_sigma_contrast_stack():
    """Stored color_contrast has shape (n_sigmas, H, W), not a single 2-D map."""
    base = np.arange(20, dtype=np.float32).reshape(4, 5)
    maps = {
        "color_chroma": fmap("color_chroma", base),
        "color_contrast": fmap("color_contrast", np.stack([base, base[::-1]])),
        "color_rg": fmap("color_rg", base - 8),
        "color_by": fmap("color_by", 8 - base),
    }
    result = build_family_map("color", maps)
    assert "color_contrast_0" in result.components
    assert "color_contrast_1" in result.components
    assert result.primary.data.shape == (4, 5)
    assert result.metadata["component_count"] == len(result.components)
