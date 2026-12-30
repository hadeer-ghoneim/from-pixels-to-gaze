"""Tests for orientation contrast, new configuration sections and diagnostics.

Synthetic data only. Also pins the hashes of the existing feature families so
that existing extraction outputs are never invalidated by new configuration.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.image_features import feature_diagnostics as diag
from src.image_features import orientation_contrast as oc
from src.image_features.feature_config import (
    CenterSurroundConfig, DiagnosticsConfig, FeatureConfig, LocalFFTConfig,
    OrientationContrastConfig,
)
from src.image_features.gabor_features import GaborBank, gabor_sigma, orientation_angles_deg

THETAS = orientation_angles_deg(8)

# Hashes of the five existing families under the default FeatureConfig, recorded
# before the new configuration sections were added.
PINNED_FAMILY_HASHES = {
    "luminance": "9055e9952f8b345d",
    "local_contrast": "092b7e5b3c3b3eda",
    "gabor": "722584e45c5eff0c",
    "fft": "e8745f8776ff095d",
    "gradients": "eea3d970aa2f7751",
}


# ------------------------------------------------------------ configuration
def test_existing_family_hashes_unchanged_by_new_sections():
    config = FeatureConfig()
    assert {f: config.family_hash(f) for f in PINNED_FAMILY_HASHES} == PINNED_FAMILY_HASHES


def test_new_sections_do_not_affect_existing_hashes():
    base = FeatureConfig()
    changed = FeatureConfig(
        orientation_contrast=OrientationContrastConfig(scales_px=((4.0, 9.0),)),
        center_surround=CenterSurroundConfig(scales_px=((2.0, 5.0),)),
        local_fft=LocalFFTConfig(window_sizes=(64,)),
        diagnostics=DiagnosticsConfig(strides=(1, 2)),
    )
    for family in PINNED_FAMILY_HASHES:
        assert base.family_hash(family) == changed.family_hash(family)
    assert "orientation_contrast" in base.to_dict()


@pytest.mark.parametrize("factory", [
    lambda: OrientationContrastConfig(scales_px=()),
    lambda: OrientationContrastConfig(scales_px=((10.0, 5.0),)),
    lambda: OrientationContrastConfig(min_energy_fraction=1.5),
    lambda: CenterSurroundConfig(scales_px=((0.0, 4.0),)),
    lambda: LocalFFTConfig(band_edges=(0.2, 0.1)),
    lambda: LocalFFTConfig(window_sizes=(4,)),
    lambda: DiagnosticsConfig(strides=(0,)),
])
def test_new_config_validation(factory):
    with pytest.raises(ValueError):
        factory()


# ------------------------------------------------------------- circular math
def test_axial_orientation_difference():
    assert oc.orientation_difference_deg(0, 157.5) == pytest.approx(22.5)
    assert oc.orientation_difference_deg(0, 90) == pytest.approx(90)
    assert oc.orientation_difference_deg(10, 190) == pytest.approx(0)
    assert oc.orientation_difference_deg(170, 10) == pytest.approx(20)
    a, b = np.array([3.0, 100.0]), np.array([175.0, 20.0])
    assert np.allclose(oc.orientation_difference_deg(a, b), oc.orientation_difference_deg(b, a))
    assert (oc.orientation_difference_deg(a, b) <= 90).all()


@pytest.mark.parametrize("theta0", [10.0, 80.0, 170.0, 0.0, 95.0])
def test_dominant_orientation_recovery_between_channels(theta0):
    energy = np.exp(2.0 * np.cos(2 * np.deg2rad(THETAS - theta0)))
    dominant = oc.dominant_orientation_deg(oc.doubled_angle_vector(energy, THETAS))
    assert oc.orientation_difference_deg(dominant, theta0) < 0.5


def test_channel_rotation_shifts_dominant_orientation():
    energy = np.exp(2.0 * np.cos(2 * np.deg2rad(THETAS - 40.0)))
    d0 = oc.dominant_orientation_deg(oc.doubled_angle_vector(energy, THETAS))
    d1 = oc.dominant_orientation_deg(oc.doubled_angle_vector(np.roll(energy, 1), THETAS))
    assert oc.orientation_difference_deg(d1, d0 + 22.5) < 1e-9


def test_theta_plus_180_gives_same_vector():
    energy = np.random.default_rng(0).random(8)
    assert np.allclose(oc.doubled_angle_vector(energy, THETAS),
                       oc.doubled_angle_vector(energy, THETAS + 180.0))


def test_noise_coherence_matches_theory_within_tolerance():
    """For K equally spaced orientations and i.i.d. energies with coefficient of
    variation c, E|z| = sigma * sqrt(K * pi) / 2 and sum(E) ~ K * mean, so the
    mean coherence is about c * sqrt(pi) / (2 * sqrt(K)). Finite samples are
    compared to this with a 10% relative tolerance."""
    rng = np.random.default_rng(1)
    energy = rng.uniform(0.5, 1.5, size=(8, 20000))
    z = oc.doubled_angle_vector(energy, THETAS, axis=0)
    coh = oc.coherence(z, energy.sum(axis=0))
    c = energy.std() / energy.mean()
    expected = c * np.sqrt(np.pi) / (2 * np.sqrt(8))
    assert coh.mean() == pytest.approx(expected, rel=0.10)
    assert coh.mean() < 0.15
    structured = np.exp(2.0 * np.cos(2 * np.deg2rad(THETAS - 30.0)))
    assert oc.coherence(oc.doubled_angle_vector(structured, THETAS), structured.sum()) > 0.5


def test_zero_energy_is_nan_without_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        zero = np.zeros(8)
        assert np.isnan(oc.coherence(oc.doubled_angle_vector(zero, THETAS), zero.sum()))
        assert np.isnan(oc.normalized_l1(zero, np.ones(8)))
        maps = oc.orientation_contrast_maps(
            np.zeros((8, 4, 12, 12)), THETAS, 8, OrientationContrastConfig())
    assert all(np.isnan(v).all() for v in maps.values())


def test_normalized_l1_properties():
    one_hot = np.eye(8)
    assert oc.normalized_l1(one_hot[0], one_hot[0]) == pytest.approx(0.0)
    assert oc.normalized_l1(one_hot[0], one_hot[4]) == pytest.approx(1.0)
    c, s = np.array([3.0, 1, 0, 0, 0, 0, 0, 0]), np.array([1.0, 1, 1, 1, 0, 0, 0, 0])
    assert oc.normalized_l1(5 * c, 0.2 * s) == pytest.approx(oc.normalized_l1(c, s))  # scale free
    assert 0 <= oc.normalized_l1(c, s) <= 1


# ------------------------------------------------------- kernels and the maps
def test_center_surround_kernels_definition():
    center, surround = oc.center_surround_kernels(8.0, 24.0, 8, 2.0)
    assert center.shape == surround.shape == (19, 19)
    assert center.sum() == pytest.approx(1) and surround.sum() == pytest.approx(1)
    mid = 9
    assert surround[mid, mid] == 0 and surround[mid, mid + 1] == 0  # r = 0 and 8 < 16
    assert surround[mid, mid + 2] > 0  # r = 16 is included
    assert center[mid, mid] == center.max()
    with pytest.raises(ValueError):
        oc.center_surround_kernels(8.0, 24.0, 8, 100.0)


def test_orientation_contrast_input_validation():
    with pytest.raises(ValueError):
        oc.orientation_contrast_maps(np.zeros((4, 4)), THETAS, 8, OrientationContrastConfig())
    with pytest.raises(ValueError):
        oc.orientation_contrast_maps(-np.ones((8, 2, 6, 6)), THETAS, 8, OrientationContrastConfig())


def test_constant_energy_has_no_contrast():
    energy = np.full((8, 4, 20, 20), 0.3)
    maps = oc.orientation_contrast_maps(energy, THETAS, 8, OrientationContrastConfig())
    assert maps["l1"].shape == (2, 5, 20, 20)
    assert np.nanmax(maps["l1"]) < 1e-6
    assert np.nanmax(np.abs(maps["energy_contrast"])) < 1e-6
    assert np.nanmax(maps["coherence_center"]) < 1e-6


def test_energy_scaling_does_not_change_l1_or_angle():
    rng = np.random.default_rng(2)
    energy = rng.random((8, 2, 16, 16)) + 0.1
    config = OrientationContrastConfig(scales_px=((8.0, 24.0),))
    a = oc.orientation_contrast_maps(energy, THETAS, 8, config)
    b = oc.orientation_contrast_maps(7.0 * energy, THETAS, 8, config)
    assert np.allclose(a["l1"], b["l1"], atol=1e-5, equal_nan=True)
    assert np.allclose(a["angle_diff_deg"], b["angle_diff_deg"], atol=1e-3, equal_nan=True)
    assert np.allclose(b["energy_contrast"], a["energy_contrast"], atol=1e-5, equal_nan=True)


def test_popout_pattern_with_gabor_bank():
    bank = GaborBank(FeatureConfig().gabor)
    image = diag.make_grating(0.0, 8.0, 192)
    patch = diag.make_grating(90.0, 8.0, 192)
    image[80:112, 80:112] = patch[80:112, 80:112]
    energy, _ = bank.energy_maps(image, stride=4)
    config = OrientationContrastConfig(scales_px=((4.0, 16.0),), inner_radius_factor=4.0)
    maps = oc.orientation_contrast_maps(energy, bank.thetas_deg, 4, config)
    center, far = (0, 0, 24, 24), (0, 0, 10, 10)  # (scale, pooled channel, row, col)
    assert maps["l1"][center] > 0.4 and maps["l1"][far] < 0.05
    assert maps["angle_diff_deg"][center] > 80 and maps["angle_diff_deg"][far] < 1
    assert maps["coherence_surround"][far] > 0.9  # uniform grating is strongly oriented


# ------------------------------------------------------------- diagnostics
def test_fwhm_of_known_curve_and_never_below_half():
    angles = np.arange(0, 180, 1.0)
    dist = np.abs(((angles - 90 + 90) % 180) - 90)
    curve = np.exp(-dist ** 2 / (2 * 10.0 ** 2))
    assert diag.fwhm_periodic(angles, curve) == pytest.approx(2.3548 * 10.0, rel=0.02)
    assert np.isnan(diag.fwhm_periodic(angles, np.ones(180)))


def test_measured_orientation_bandwidth_agrees_with_analytic_value():
    config = FeatureConfig()
    wavelength = 8.0
    table = diag.orientation_tuning_summary(config, (wavelength,)).iloc[0]
    sigma = gabor_sigma(wavelength, config.gabor.bandwidth_octaves)
    analytic = np.degrees(2 * np.sqrt(2 * np.log(2)) * config.gabor.aspect_ratio
                          / (2 * np.pi * sigma / wavelength))
    assert table["fwhm_kernel_deg"] == pytest.approx(analytic, rel=0.05)
    assert table["fwhm_grating_deg"] == pytest.approx(table["fwhm_kernel_deg"], rel=0.05)
    assert 0.2 < table["midpoint_ratio"] < 0.7  # coverage dip between channels
    assert table["neighbor_ratio"] < table["midpoint_ratio"]


def test_kernel_tuning_is_symmetric_and_peaks_at_preferred_angle():
    config = FeatureConfig()
    from src.image_features.gabor_features import make_gabor_kernel
    kernel = make_gabor_kernel(8.0, 0.0, config.gabor)
    angles = np.array([0.0, 10.0, 170.0, 90.0])
    values = diag.kernel_orientation_tuning(kernel, 8.0, angles)
    assert values[0] == values.max()
    assert values[1] == pytest.approx(values[2], rel=1e-6)  # +10 and -10 degrees
    assert values[3] < 1e-6 * values[0]


def test_wavelength_four_is_phase_invariant_and_has_no_nyquist_leakage():
    config = FeatureConfig()
    stats = diag.phase_invariance(config, 4.0, size=96, margin=24)
    assert stats["phase_cv"] < 0.01 and stats["spatial_cv"] < 0.01
    assert stats["mean_energy"] == pytest.approx(0.2, rel=0.05)  # amplitude 0.4 -> 0.4 / 2
    assert diag.nyquist_leakage(4.0, 0.0, config) < 1e-5
    assert diag.nyquist_leakage(2.5, 0.0, config) > 1e-2  # near Nyquist it does leak


def test_block_periodicity_detects_jpeg_blocking():
    from src.image_features.image_preprocessing import gaussian_filter
    rng = np.random.default_rng(3)
    walk = np.clip(np.cumsum(rng.normal(size=(256, 256, 3)), axis=0) * 0.02 + 0.5, 0, 1)
    smooth = np.stack([gaussian_filter(walk[..., c].astype(np.float32), 3.0) for c in range(3)], -1)

    def gradient(img):
        return np.abs(np.diff(img.mean(axis=2), axis=1))

    blocky = gradient(diag.jpeg_recompress(smooth, quality=10))
    clean = gradient(smooth)
    assert diag.block_periodicity(blocky, 8) > 5 * diag.block_periodicity(blocky, 7)
    assert diag.block_periodicity(blocky, 8) > 3 * diag.block_periodicity(clean, 8)
    assert diag.block_periodicity(rng.random((128, 128)), 8) < 0.05


def test_sampling_error_grows_with_stride_for_fine_detail_only():
    h, w = 210, 336  # one fifth of the stimulus size
    y, x = np.mgrid[0:h, 0:w]
    arrays = {
        "smooth": (np.sin(x / 40.0) + np.cos(y / 50.0)).astype(np.float32),
        "noise": np.random.default_rng(4).random((h, w)).astype(np.float32),
        "stack": np.stack([np.sin(x / 40.0), np.cos(y / 30.0)]).astype(np.float32),
    }
    px, py = diag.uniform_points(w, h, 2000, seed=0)
    table = diag.sampling_error_by_stride(arrays, (1, 2, 4, 8), px, py)
    get = lambda f, s: table[(table.feature == f) & (table.stride == s)].nrmse.mean()  # noqa: E731
    assert get("smooth", 1) == pytest.approx(0.0, abs=1e-6)
    assert get("smooth", 8) < 0.02
    assert get("noise", 8) > 0.5 and get("noise", 8) >= get("noise", 2) > get("noise", 1)
    assert get("noise", 8) > 20 * get("smooth", 8)
    assert set(table[table.feature == "stack"].channel) == {0, 1}
    first = diag.uniform_points(10, 10, 5, 0)[0].tolist()
    assert first == diag.uniform_points(10, 10, 5, 0)[0].tolist()


def test_stride_cost_table_and_jpeg_sensitivity_run():
    table = diag.stride_cost_table((4, 8), n_maps=32)
    assert table.loc[table.stride == 4, "gb_total"].item() > table.loc[table.stride == 8, "gb_total"].item()
    config = FeatureConfig(diagnostics=DiagnosticsConfig(jpeg_qualities=(50,)))
    rgb = np.random.default_rng(5).random((48, 48, 3)).astype(np.float32)
    result = diag.jpeg_sensitivity(rgb, config, stride=8)
    assert len(result) == 4 and result["pearson_r"].between(-1, 1).all()


def test_run_image_diagnostics_on_synthetic_files(tmp_path):
    from PIL import Image
    from src.image_features.feature_config import PreprocessingConfig
    rng = np.random.default_rng(6)
    paths = []
    for i in range(3):
        path = tmp_path / f"s{i}.png"
        Image.fromarray(rng.integers(0, 256, (48, 64, 3), dtype=np.uint8)).save(path)
        paths.append(path)
    config = FeatureConfig(
        preprocessing=PreprocessingConfig(expected_size=(64, 48)),
        diagnostics=DiagnosticsConfig(n_sample_points=200, jpeg_qualities=(50,), max_images=2),
    )
    result = diag.run_image_diagnostics(paths, config)
    assert set(result) == {"stride_error", "jpeg_sensitivity", "block_periodicity"}
    assert result["stride_error"]["image"].nunique() == 2  # max_images respected
    assert set(result["stride_error"]["feature"]) == {
        "luminance", "grad_magnitude", "local_contrast", "gabor_by_orientation",
        "gabor_by_wavelength"}
    assert len(result["block_periodicity"]) == 2 * 4
    assert (result["stride_error"].query("stride == 1")["nrmse"].dropna() < 1e-6).all()


# ===========================================================================
# New families: center-surround, local FFT, orientation contrast integration
# ===========================================================================
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

from src.image_features import feature_visualization as viz  # noqa: E402
from src.image_features.contrast_features import extract_center_surround_features  # noqa: E402
from src.image_features.feature_config import (  # noqa: E402
    FAMILIES, ContrastConfig, GaborConfig, GradientConfig, LuminanceConfig,
    PreprocessingConfig,
)
from src.image_features.feature_extraction_pipeline import (  # noqa: E402
    benchmark_extraction, estimate_costs, extract_family, process_image, run_extraction,
)
from src.image_features.feature_maps import (  # noqa: E402
    DependencyError, FeatureMap, FeatureStore, derive_maps,
)
from src.image_features.feature_validation import (  # noqa: E402
    alignment_check_contextual, run_synthetic_validation, validate_family_file, validate_outputs,
)
from src.image_features.fft_features import local_band_bin_counts, local_fft_features  # noqa: E402

BASE = ("luminance", "local_contrast", "gabor", "fft", "gradients")
NEW = ("orientation_contrast", "center_surround", "local_fft", "color")


def small_config(width: int = 64, height: int = 48) -> FeatureConfig:
    return FeatureConfig(
        preprocessing=PreprocessingConfig(expected_size=(width, height)),
        luminance=LuminanceConfig(local_sigmas=(2.0,), stride=2),
        contrast=ContrastConfig(sigmas=(2.0,), stride=2),
        gabor=GaborConfig(wavelengths_px=(4.0, 8.0), stride=4),
        gradients=GradientConfig(stride=2),
        orientation_contrast=OrientationContrastConfig(scales_px=((4.0, 12.0),)),
        center_surround=CenterSurroundConfig(scales_px=((2.0, 6.0), (4.0, 12.0)), stride=2),
        local_fft=LocalFFTConfig(window_sizes=(16, 32), hop_px=8, min_bins_per_band=4),
    )


def make_small_project(root: Path, n: int = 2) -> Path:
    images = root / "data" / "raw" / "stimuli" / "images"
    images.mkdir(parents=True)
    rng = np.random.default_rng(0)
    rows = []
    for i in range(n):
        name = f"img{i}.png"
        Image.fromarray(rng.integers(0, 256, (48, 64, 3), dtype=np.uint8)).save(images / name)
        rel = f"data/raw/stimuli/images/{name}"
        rows.append({"image_name": name, "representative_path": rel,
                     "number_of_matches": 1, "all_matching_paths": rel})
    (root / "data" / "processed").mkdir(parents=True)
    pd.DataFrame(rows).to_csv(root / "data" / "processed" / "image_manifest.csv", index=False)
    return images


# ------------------------------------------------------------------ configuration
def test_family_order_and_dependency_hashing():
    from dataclasses import replace
    assert FAMILIES.index("gabor") < FAMILIES.index("orientation_contrast")
    base = FeatureConfig()
    gabor_changed = replace(base, gabor=GaborConfig(aspect_ratio=0.6))
    assert base.family_hash("orientation_contrast") != gabor_changed.family_hash("orientation_contrast")
    assert base.family_hash("center_surround") == gabor_changed.family_hash("center_surround")
    contrast_changed = replace(base, contrast=ContrastConfig(sigmas=(9.0,)))
    assert base.family_hash("orientation_contrast") == contrast_changed.family_hash("orientation_contrast")
    assert len({base.family_hash(f) for f in FAMILIES}) == len(FAMILIES)
    assert base.stride_for("orientation_contrast") == base.gabor.stride
    assert base.stride_for("local_fft") == base.local_fft.hop_px


# ------------------------------------------------------------------- extractors
def test_center_surround_and_local_fft_outputs():
    config = small_config()
    lum = np.random.default_rng(0).random((48, 64)).astype(np.float32)
    maps, scalars = extract_center_surround_features(lum, config.center_surround)
    assert {k: v.shape for k, v in maps.items()} == {k: (2, 24, 32) for k in maps}
    assert scalars["scales_px"].shape == (2, 2) and (maps["dog_abs"] >= 0).all()
    lf, sc = local_fft_features(lum, config.local_fft)
    assert lf["local_fft_band_rms"].shape == (2, 3, 6, 8)
    assert lf["local_fft_total_rms"].shape == (2, 6, 8)
    assert sc["band_valid"].tolist() == [[0, 1, 1], [1, 1, 1]]  # 16 px window: no low band bins
    assert np.isnan(lf["local_fft_band_rms"][0, 0]).all()
    assert np.isfinite(lf["local_fft_band_rms"][1]).all()


def test_local_fft_bin_counts_and_32px_limitation():
    counts32 = local_band_bin_counts(32, (1 / 32, 1 / 8))
    counts64 = local_band_bin_counts(64, (1 / 32, 1 / 8))
    assert counts32[0] == 4 and counts64[0] == 12
    assert counts32.sum() <= 32 * 32 and counts64.sum() <= 64 * 64
    with pytest.raises(ValueError):
        LocalFFTConfig(window_sizes=(33,))


def test_synthetic_validation_suite_passes():
    result = run_synthetic_validation()
    assert len(result) >= 15
    assert result["passed"].all(), result[~result["passed"]].to_string()


def test_nan_aware_bilinear_sampling():
    data = np.ones((1, 4, 4), np.float32)
    data[0, 1, 2] = np.nan
    fmap = FeatureMap("m", data, 4, 4, 1)
    assert np.isfinite(fmap.sample(1.5, 0.5)).all()  # exactly at a cell center away from the NaN
    assert np.isfinite(fmap.sample(1.5, 1.5)).all()  # zero weight on the NaN neighbor
    assert np.isnan(fmap.sample(2.0, 1.5)).all()  # positive weight on a NaN neighbor


def test_derive_maps_from_stored_maps():
    cs = {"cs_contrast_center": FeatureMap("c", np.full((1, 4, 4), 0.2, np.float32), 8, 8, 2),
          "cs_contrast_surround": FeatureMap("s", np.full((1, 4, 4), 0.1, np.float32), 8, 8, 2)}
    derived = derive_maps("center_surround", cs)
    assert np.allclose(derived["cs_contrast_diff"].data, 0.1)
    assert np.allclose(derived["cs_contrast_log_ratio"].data, np.log(0.2001 / 0.1001), atol=1e-5)
    band = np.full((1, 3, 2, 2), 0.3, np.float32)
    band[0, 0] = np.nan
    lf = {"local_fft_band_rms": FeatureMap("b", band, 16, 16, 8),
          "local_fft_total_rms": FeatureMap("t", np.full((1, 2, 2), 0.6, np.float32), 16, 16, 8)}
    fraction = derive_maps("local_fft", lf)["local_fft_band_fraction"].data
    assert np.isnan(fraction[0, 0]).all() and np.allclose(fraction[0, 1], 0.25)


# ------------------------------------------------- pipeline integration and caches
def test_full_pipeline_with_all_families_and_store(tmp_path):
    make_small_project(tmp_path)
    config = small_config()
    summary = run_extraction(tmp_path, config)
    assert (summary.count("computed"), summary.count("failed")) == (2, 0)
    out = summary.output_dir
    for family in FAMILIES:
        assert (out / family / "img0.npz").is_file()
    names = ["img0.png", "img1.png"]
    report = validate_outputs(names, out, config)
    assert report["valid"].all(), report[~report["valid"]].to_string()

    store = FeatureStore(out, config)
    maps = store.load_maps("img0.png")
    assert {"oc_l1", "dog_signed", "cs_contrast_diff", "local_fft_band_rms",
            "local_fft_band_fraction", "gabor_aggregate_energy"} <= set(maps)
    assert maps["oc_l1"].data.shape[:2] == (1, 3)  # one scale; pooled plus two wavelengths
    xs, ys = np.array([5.0, 32.0, 60.0]), np.array([5.0, 24.0, 40.0])
    assert store.sample("img0.png", "cs_contrast_log_ratio", xs, ys).shape == (2, 3)
    fraction = store.sample("img0.png", "local_fft_band_fraction", xs, ys)
    assert np.isnan(fraction[0, 0]).all() and np.isfinite(fraction[1]).all()  # 16 px low band
    table = pd.read_csv(out / "combined_features" / "global_descriptors.csv")
    assert not table[[c for c in table.columns if c.startswith("mean_dog_abs")]].isna().any().any()
    errors = alignment_check_contextual(
        store, "img0.png", tmp_path / "data/raw/stimuli/images/img0.png", config)
    assert errors["center_surround_max_abs_error"] < 2e-3
    assert errors["local_fft_max_abs_error"] < 2e-3
    assert errors["orientation_contrast_max_abs_error"] < 0.1  # degrees at float16 resolution


def test_backward_compatibility_with_existing_outputs(tmp_path):
    make_small_project(tmp_path)
    config = small_config()
    first = run_extraction(tmp_path, config, families=BASE)
    out = first.output_dir
    stamps = {f: (out / f / "img0.npz").stat().st_mtime_ns for f in BASE}
    store = FeatureStore(out, config)
    older = store.load_maps("img0.png")  # newer families absent: skipped, no error
    assert "oc_l1" not in older and "luminance" in older
    with pytest.raises(FileNotFoundError):
        store.load_maps("img0.png", ("center_surround",))
    early = pd.read_csv(out / "combined_features" / "global_descriptors.csv")
    assert early[[c for c in early.columns if c.startswith("mean_dog_abs")]].isna().all().all()

    second = run_extraction(tmp_path, config)
    assert all(r.computed == list(NEW) and set(r.cached) == set(BASE) for r in second.results)
    assert {f: (out / f / "img0.npz").stat().st_mtime_ns for f in BASE} == stamps  # untouched


def test_orientation_contrast_is_derived_without_loading_the_image(tmp_path):
    from dataclasses import replace
    images = make_small_project(tmp_path)
    config = small_config()
    out = run_extraction(tmp_path, config).output_dir
    stored = np.load(out / "orientation_contrast" / "img0.npz")["oc_l1"].astype(np.float32)
    for path in images.iterdir():
        path.unlink()  # any attempt to load an image would now fail

    changed = replace(config, orientation_contrast=OrientationContrastConfig(
        scales_px=((4.0, 12.0),), inner_radius_factor=3.0))
    summary = run_extraction(tmp_path, changed, families=("orientation_contrast",))
    assert summary.count("failed") == 0 and summary.count("computed") == 2
    assert summary.results[0].computed == ["orientation_contrast"]
    # unchanged parameters and a forced rebuild reproduce the same values from stored Gabor files
    run_extraction(tmp_path, config, families=("orientation_contrast",), force=True)
    again = np.load(out / "orientation_contrast" / "img0.npz")["oc_l1"].astype(np.float32)
    assert np.array_equal(stored, again, equal_nan=True)


def test_missing_gabor_dependency_is_reported(tmp_path):
    make_small_project(tmp_path)
    config = small_config()
    summary = run_extraction(tmp_path, config, families=("orientation_contrast",))
    assert summary.count("failed") == 2
    assert {r.error_type for r in summary.results} == {"DependencyError"}
    assert "gabor" in summary.results[0].error_message
    assert not (summary.output_dir / "orientation_contrast" / "img0.npz").exists()


def test_gabor_change_invalidates_derived_family_only_where_needed(tmp_path):
    from dataclasses import replace
    make_small_project(tmp_path, n=1)
    config = small_config()
    run_extraction(tmp_path, config)
    changed = replace(config, gabor=GaborConfig(wavelengths_px=(4.0, 8.0), aspect_ratio=0.6, stride=4))
    result = run_extraction(tmp_path, changed).results[0]
    assert result.computed == ["gabor", "orientation_contrast"]
    assert set(result.cached) == {"luminance", "local_contrast", "fft", "gradients",
                                  "center_surround", "local_fft", "color"}
    only_cs = run_extraction(tmp_path, replace(changed, center_surround=CenterSurroundConfig(
        scales_px=((3.0, 9.0),), stride=2))).results[0]
    assert only_cs.computed == ["center_surround"]


def test_process_image_failure_for_missing_image_names_the_family_need(tmp_path):
    out = tmp_path / "out"
    result = process_image("x.png", tmp_path / "missing.png", out, small_config(),
                           ("center_surround",), None)
    assert result.status == "failed" and result.error_type == "ImageLoadError"


def test_extract_family_rejects_derived_family():
    with pytest.raises(ValueError):
        extract_family("orientation_contrast", np.zeros((8, 8), np.float32), small_config())
    with pytest.raises(DependencyError):
        from src.image_features.feature_extraction_pipeline import _gabor_source
        _gabor_source(Path("nowhere"), "a.png", small_config(), None)


def test_cost_estimate_and_benchmark():
    config = small_config()
    bench = benchmark_extraction(config, n_synthetic=1)
    assert set(bench["family"]) == set(FAMILIES) | {"total"}
    assert (bench["seconds_per_image"] > 0).all() and (bench["mb_per_image"] > 0).all()
    costs = estimate_costs(config, n_images=100, benchmark=bench)
    assert {"raw_gb_total", "measured_gb_total", "hours_total"} <= set(costs.columns)
    assert costs.loc[costs.family == "total", "raw_gb_total"].item() > 0
    with pytest.raises(ValueError):
        benchmark_extraction(config, families=("orientation_contrast",))


def test_validation_flags_a_broken_local_fft_file(tmp_path):
    make_small_project(tmp_path, n=1)
    config = small_config()
    out = run_extraction(tmp_path, config, families=("local_fft",)).output_dir
    path = out / "local_fft" / "img0.npz"
    assert validate_family_file(path, "local_fft", config, (64, 48)) == []
    with np.load(path) as data:
        arrays = {k: data[k] for k in data.files}
    arrays["local_fft_band_rms"][0, 0, 0, 0] = 0.0  # an invalid band must be all NaN, never partly zero
    np.savez(path, **arrays)
    problems = validate_family_file(path, "local_fft", config, (64, 48))
    assert any("not all NaN" in p for p in problems)


# ------------------------------------------------------------ visualization
def test_new_visualizations_return_figures(tmp_path):
    make_small_project(tmp_path, n=1)
    config = small_config()
    out = run_extraction(tmp_path, config).output_dir
    store = FeatureStore(out, config)
    maps = store.load_maps("img0.png")
    _, oc_scalars = store.load_family("img0.png", "orientation_contrast")
    _, cs_scalars = store.load_family("img0.png", "center_surround")
    _, lf_scalars = store.load_family("img0.png", "local_fft")
    from matplotlib.figure import Figure
    figures = [
        viz.plot_orientation_contrast(maps, 0, oc_scalars["scales_px"]),
        viz.plot_orientation_contrast_by_wavelength(maps, 0, np.array([4.0, 8.0])),
        viz.plot_center_surround(maps, maps, 1, cs_scalars["scales_px"]),
        viz.plot_local_fft_bands(maps, 0, lf_scalars["window_sizes"], lf_scalars["band_valid"],
                                 lf_scalars["band_bin_counts"]),
        viz.plot_local_fft_bands(maps, 1, lf_scalars["window_sizes"], lf_scalars["band_valid"],
                                 lf_scalars["band_bin_counts"]),
        viz.plot_local_fft_window_comparison(maps, 1, lf_scalars["window_sizes"], lf_scalars["band_valid"]),
    ]
    energy = np.random.default_rng(0).random((2, 48, 64)).astype(np.float32)
    figures.append(viz.plot_wavelength_stride_crops(energy, np.array([4.0, 8.0]), (1, 2, 4), (8, 40, 8, 56)))
    h, w = 48, 64
    px, py = diag.uniform_points(w, h, 100, 0)
    table = diag.sampling_error_by_stride({"luminance": energy[0]}, (1, 2, 4), px, py)
    figures.append(viz.plot_stride_error(table))
    syn = diag.run_synthetic_diagnostics(
        FeatureConfig(gabor=GaborConfig(wavelengths_px=(4.0,), n_orientations=4)))
    figures.append(viz.plot_frequency_tuning(syn["frequency_tuning"]))
    rgb = np.random.default_rng(1).random((48, 48, 3)).astype(np.float32)
    figures.append(viz.plot_jpeg_sensitivity(diag.jpeg_sensitivity(
        rgb, FeatureConfig(diagnostics=DiagnosticsConfig(jpeg_qualities=(50,))), stride=8)))
    assert all(isinstance(f, Figure) for f in figures)
    for fig in figures[:3]:
        fig.savefig(tmp_path / "check.png")  # renders without a GUI backend
    with pytest.raises(ValueError):
        viz.plot_orientation_contrast_by_wavelength(
            {k: FeatureMap(k, v.data[:, :1], v.image_width, v.image_height, v.stride)
             for k, v in maps.items() if k.startswith("oc_")}, 0, np.array([4.0, 8.0]))


# ------------------------------------------------------ diagnostics, recommendations
def test_recommendations_and_saving(tmp_path):
    config = FeatureConfig(gabor=GaborConfig(wavelengths_px=(4.0, 8.0)))
    synthetic = diag.run_synthetic_diagnostics(config)
    result = diag.recommend(config, synthetic)
    assert {"topic", "status", "message"} <= set(result.columns)
    assert (result[result.topic.str.startswith("orientation coverage")].status == "review").all()
    assert (result[result.topic.str.startswith("wavelength stability")].status == "ok").all()
    assert result[result.topic == "storage stride"].status.item() == "insufficient data"
    paths = diag.save_diagnostics(synthetic, tmp_path / "diagnostics")
    assert len(paths) == 4 and all(p.is_file() for p in paths)

    real = {
        "stride_error": pd.DataFrame({
            "feature": ["luminance"] * 4 + ["gabor_by_wavelength"] * 4,
            "stride": [1, 2, 4, 8] * 2, "nrmse": [0, .02, .05, .2, 0, .02, .06, .08],
            "channel": 0, "pearson_r": 1.0, "image": "a"}),
        "jpeg_sensitivity": pd.DataFrame({"jpeg_quality": 75, "wavelength_px": [4.0, 8.0],
                                          "pearson_r": [0.7, 0.99], "mean_relative_change": 0.0}),
        "block_periodicity": pd.DataFrame({"image": "a", "wavelength_px": [4.0, 8.0],
                                           "periodicity_8px": [0.5, 0.1], "periodicity_7px_control": [0.1, 0.1]}),
    }
    with_real = diag.recommend(config, synthetic, real).set_index("topic")
    assert with_real.loc["wavelength stability, 4 px", "status"] == "review"
    assert "JPEG" in with_real.loc["wavelength stability, 4 px", "message"]
    assert with_real.loc["wavelength stability, 8 px", "status"] == "ok"
    assert with_real.loc["storage stride, luminance", "status"] == "ok"  # NRMSE 0.05 at stride 4
    assert "largest stride within the threshold: 4" in with_real.loc["storage stride, luminance", "message"]
    coarse = FeatureConfig(luminance=LuminanceConfig(stride=8), gabor=GaborConfig(wavelengths_px=(4.0, 8.0)))
    flagged = diag.recommend(coarse, synthetic, real).set_index("topic")
    assert flagged.loc["storage stride, luminance", "status"] == "review"  # NRMSE 0.2 at stride 8
