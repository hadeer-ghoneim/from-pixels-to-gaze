"""Synthetic tests for computational color-opponent features."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.image_features.color_features import extract_color_features, rgb_to_opponent
from src.image_features.feature_config import ColorConfig, FeatureConfig, PreprocessingConfig
from src.image_features.feature_extraction_pipeline import run_extraction
from src.image_features.feature_maps import FeatureStore
from src.image_features.feature_validation import alignment_check_contextual, validate_family_file
from src.image_features.feature_visualization import plot_color_feature_maps
from src.image_features.image_preprocessing import prepare_image


def test_achromatic_image_has_zero_opponency():
    gray = np.full((24, 32, 3), 0.4, dtype=np.float32)
    rg, by = rgb_to_opponent(gray)
    assert np.max(np.abs(rg)) < 1e-6
    assert np.max(np.abs(by)) < 1e-6
    maps, scalars = extract_color_features(gray, ColorConfig())
    assert maps["color_chroma"].max() < 1e-6
    assert bool(scalars["is_gray"])
    assert float(scalars["achromatic_fraction"]) == pytest.approx(1.0)


def test_red_green_opponency_has_opposite_signs():
    rgb = np.zeros((20, 30, 3), dtype=np.float32)
    rgb[:, :15, 0] = 1.0
    rgb[:, 15:, 1] = 1.0
    rg, _ = rgb_to_opponent(rgb)
    assert float(rg[:, :15].mean()) > 0
    assert float(rg[:, 15:].mean()) < 0


def test_blue_yellow_opponency_has_opposite_signs():
    rgb = np.zeros((20, 30, 3), dtype=np.float32)
    rgb[:, :15, 2] = 1.0
    rgb[:, 15:, 0:2] = 1.0
    _, by = rgb_to_opponent(rgb)
    assert float(by[:, :15].mean()) > 0
    assert float(by[:, 15:].mean()) < 0


def test_lab_space_and_invalid_inputs():
    rgb = np.random.default_rng(3).random((12, 14, 3), dtype=np.float32)
    rg, by = rgb_to_opponent(rgb, "lab")
    assert rg.shape == by.shape == (12, 14)
    with pytest.raises(ValueError):
        rgb_to_opponent(np.zeros((4, 4), dtype=np.float32))
    with pytest.raises(ValueError):
        ColorConfig(space="unknown")


def test_color_pipeline_storage_and_cache(tmp_path):
    image_dir = tmp_path / "data/raw/stimuli/images"
    image_dir.mkdir(parents=True)
    rgb = np.zeros((24, 32, 3), dtype=np.uint8)
    rgb[:, :16, 0] = 255
    rgb[:, 16:, 1] = 255
    Image.fromarray(rgb).save(image_dir / "color.png")
    manifest_dir = tmp_path / "data/processed"
    manifest_dir.mkdir(parents=True)
    rel = "data/raw/stimuli/images/color.png"
    pd.DataFrame([{"image_name":"color.png", "representative_path":rel,
                   "number_of_matches":1, "all_matching_paths":rel}]).to_csv(
        manifest_dir / "image_manifest.csv", index=False)
    config = FeatureConfig(preprocessing=PreprocessingConfig(expected_size=(32, 24)))
    first = run_extraction(tmp_path, config, families=("color",))
    assert first.count("failed") == 0 and first.count("computed") == 1
    store = FeatureStore(first.output_dir, config)
    maps, scalars = store.load_family("color.png", "color")
    assert set(maps) == {"color_rg", "color_by", "color_chroma", "color_contrast_rg",
                         "color_contrast_by", "color_contrast"}
    assert maps["color_rg"].data.shape == (6, 8)
    assert float(scalars["global_std_rg"]) > 0
    assert validate_family_file(first.output_dir / "color" / "color.npz", "color", config) == []
    errors = alignment_check_contextual(store, "color.png", image_dir / "color.png", config)
    assert errors["color_max_abs_error"] < 2e-3
    from matplotlib.figure import Figure
    assert isinstance(plot_color_feature_maps(store.load_maps("color.png")), Figure)
    second = run_extraction(tmp_path, config, families=("color",))
    assert second.count("cached") == 1


def test_prepare_image_preserves_rgb_and_legacy_luminance_api(tmp_path):
    path = tmp_path / "rgb.png"
    Image.fromarray(np.full((8, 9, 3), [255, 0, 0], dtype=np.uint8)).save(path)
    config = PreprocessingConfig(expected_size=(9, 8))
    prepared = prepare_image(path, config, keep_rgb=True)
    assert prepared.rgb.shape == (8, 9, 3)
    assert prepared.rgb[0, 0, 0] == pytest.approx(1.0)
    without_rgb = prepare_image(path, config, keep_rgb=False)
    assert without_rgb.rgb is None


def test_color_hash_ignores_luminance_only_preprocessing_parameters():
    from dataclasses import replace
    base = FeatureConfig()
    changed_luma = replace(base, preprocessing=replace(
        base.preprocessing, luminance_weights=(0.3, 0.6, 0.1), linearize_srgb=True))
    assert base.family_hash("color") == changed_luma.family_hash("color")
    changed_boundary = replace(base, preprocessing=replace(base.preprocessing, boundary="edge"))
    assert base.family_hash("color") != changed_boundary.family_hash("color")
