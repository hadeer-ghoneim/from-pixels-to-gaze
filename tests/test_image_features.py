"""Part 3 tests. Synthetic images only; no dataset, downloads or network."""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.image_features.contrast_features import local_std
from src.image_features.feature_config import (
    ContrastConfig, FeatureConfig, FFTConfig, GaborConfig, GradientConfig,
    LuminanceConfig, PreprocessingConfig,
)
from src.image_features.feature_extraction_pipeline import (
    estimate_storage, extract_family, run_extraction,
)
from src.image_features.feature_maps import FeatureMap, FeatureStore, StaleFeatureError
from src.image_features.feature_validation import alignment_check, validate_outputs
from src.image_features.fft_features import (
    extract_fft_features, fft_power_spectrum, frequency_grid,
)
from src.image_features.gabor_features import (
    GaborBank, gabor_sigma, kernel_radius, make_gabor_kernel,
)
from src.image_features.gradient_features import (
    gradient_orientation, sobel_gradients,
)
from src.image_features.image_loader import (
    ImageLoadError, ImageSizeError, ManifestError, list_image_files, load_image,
    load_manifest,
)
from src.image_features.image_preprocessing import (
    block_mean, gaussian_filter, prepare_luminance, srgb_to_linear, to_luminance,
)

W, H = 64, 48


def tiny_config(w: int = W, h: int = H) -> FeatureConfig:
    return FeatureConfig(
        preprocessing=PreprocessingConfig(expected_size=(w, h)),
        luminance=LuminanceConfig(local_sigmas=(2.0, 4.0), stride=1),
        contrast=ContrastConfig(sigmas=(2.0, 4.0), stride=2),
        gabor=GaborConfig(stride=4),
        gradients=GradientConfig(stride=2),
        fft=FFTConfig(),
    )


def grating(theta_deg: float, wavelength: float, size: int = 64) -> np.ndarray:
    y, x = np.mgrid[0:size, 0:size].astype(np.float64)
    t = np.deg2rad(theta_deg)
    return (0.5 + 0.4 * np.cos(2 * np.pi * (x * np.cos(t) + y * np.sin(t)) / wavelength)).astype(
        np.float32)


def make_project(root: Path, n: int = 3, extra_rows: tuple[dict, ...] = ()) -> None:
    images = root / "data" / "raw" / "stimuli" / "images"
    images.mkdir(parents=True)
    rng = np.random.default_rng(0)
    rows = []
    for i in range(n):
        name = f"img{i}.png"
        Image.fromarray(rng.integers(0, 256, (H, W, 3), dtype=np.uint8)).save(images / name)
        rel = f"data/raw/stimuli/images/{name}"
        rows.append({"image_name": name, "representative_path": rel,
                     "number_of_matches": 1, "all_matching_paths": rel})
    rows.extend(extra_rows)
    (root / "data" / "processed").mkdir(parents=True)
    pd.DataFrame(rows).to_csv(root / "data" / "processed" / "image_manifest.csv", index=False)


# ---------------------------------------------------------------- loading
def test_load_rgb_gray_and_rgba(tmp_path):
    Image.fromarray(np.full((H, W, 3), 255, np.uint8)).save(tmp_path / "rgb.png")
    Image.fromarray(np.full((H, W), 128, np.uint8)).save(tmp_path / "gray.png")
    Image.fromarray(np.full((H, W, 4), 255, np.uint8)).save(tmp_path / "rgba.png")
    rgb = load_image(tmp_path / "rgb.png", (W, H))
    assert rgb.pixels.shape == (H, W, 3) and rgb.pixels.max() == pytest.approx(1.0)
    gray = load_image(tmp_path / "gray.png")
    assert gray.pixels.shape == (H, W) and gray.pixels[0, 0] == pytest.approx(128 / 255)
    assert load_image(tmp_path / "rgba.png").pixels.shape == (H, W, 3)
    assert (rgb.width, rgb.height) == (W, H)


def test_load_errors(tmp_path):
    with pytest.raises(ImageLoadError):
        load_image(tmp_path / "missing.png")
    (tmp_path / "bad.jpg").write_bytes(b"not an image")
    with pytest.raises(ImageLoadError):
        load_image(tmp_path / "bad.jpg")
    Image.fromarray(np.zeros((32, 32), np.uint8)).save(tmp_path / "small.png")
    with pytest.raises(ImageSizeError):
        load_image(tmp_path / "small.png", (W, H))
    with pytest.raises(ImageLoadError):
        load_image(tmp_path / "._hidden.jpg")


def test_macos_metadata_ignored(tmp_path):
    (tmp_path / "__MACOSX").mkdir()
    for path in (tmp_path / "a.png", tmp_path / "._a.png", tmp_path / "__MACOSX" / "b.png"):
        Image.fromarray(np.zeros((4, 4), np.uint8)).save(path)
    assert [p.name for p in list_image_files(tmp_path)] == ["a.png"]


def test_manifest_integration_and_validation(tmp_path):
    make_project(tmp_path)
    manifest = load_manifest(tmp_path / "data/processed/image_manifest.csv", tmp_path)
    assert manifest["image_name"].tolist() == ["img0.png", "img1.png", "img2.png"]
    assert all(Path(p).is_file() for p in manifest["resolved_path"])

    frame = pd.read_csv(tmp_path / "data/processed/image_manifest.csv")
    frame["representative_path"] = frame["representative_path"].str.replace("/", "\\", regex=False)
    frame.to_csv(tmp_path / "windows.csv", index=False)
    assert all(Path(p).is_file() for p in load_manifest(tmp_path / "windows.csv", tmp_path)["resolved_path"])

    frame.drop(columns=["all_matching_paths"]).to_csv(tmp_path / "cols.csv", index=False)
    with pytest.raises(ManifestError):
        load_manifest(tmp_path / "cols.csv", tmp_path)
    pd.concat([frame, frame.iloc[:1]]).to_csv(tmp_path / "dup.csv", index=False)
    with pytest.raises(ManifestError):
        load_manifest(tmp_path / "dup.csv", tmp_path)
    meta = frame.copy()
    meta.loc[0, "representative_path"] = "__MACOSX/x/._img0.png"
    meta.to_csv(tmp_path / "meta.csv", index=False)
    with pytest.raises(ManifestError):
        load_manifest(tmp_path / "meta.csv", tmp_path)


# ---------------------------------------------------------- preprocessing
def test_grayscale_conversion():
    red = np.zeros((2, 2, 3), np.float32)
    red[..., 0] = 1
    assert to_luminance(red)[0, 0] == pytest.approx(0.2126)
    assert to_luminance(np.ones((2, 2, 3), np.float32))[0, 0] == pytest.approx(1.0)
    gray = np.full((2, 2), 0.3, np.float32)
    assert np.allclose(to_luminance(gray), 0.3)
    assert srgb_to_linear(np.array([0.5]))[0] == pytest.approx(0.214, abs=1e-3)
    with pytest.raises(ValueError):
        to_luminance(np.zeros((2, 2, 2)))


def test_prepare_luminance_preserves_size(tmp_path):
    make_project(tmp_path, n=1)
    prepared = prepare_luminance(tmp_path / "data/raw/stimuli/images/img0.png",
                                 PreprocessingConfig(expected_size=(W, H)))
    assert prepared.luminance.shape == (H, W) and (prepared.width, prepared.height) == (W, H)
    assert 0 <= prepared.luminance.min() and prepared.luminance.max() <= 1


@pytest.mark.parametrize("mode", ["reflect", "symmetric", "edge"])
def test_gaussian_boundary_preserves_constant(mode):
    out = gaussian_filter(np.full((20, 30), 0.7, np.float32), 3.0, mode)
    assert out.shape == (20, 30) and np.allclose(out, 0.7, atol=1e-6)


def test_gaussian_constant_mode_darkens_border():
    out = gaussian_filter(np.ones((60, 80), np.float32), 3.0, "constant")
    assert out[0, 0] < 0.5 and out[30, 40] == pytest.approx(1.0, abs=1e-5)


def test_block_mean_partial_blocks():
    arr = np.arange(30, dtype=np.float32).reshape(5, 6)
    out = block_mean(arr, 4)
    assert out.shape == (2, 2)
    assert out[0, 0] == pytest.approx(arr[:4, :4].mean())
    assert out[1, 1] == pytest.approx(arr[4:, 4:].mean())
    assert np.array_equal(block_mean(arr, 1), arr)


# ------------------------------------------------------------ local contrast
def test_local_contrast_constant_and_split():
    assert np.allclose(local_std(np.full((H, W), 0.4, np.float32), 4.0), 0, atol=1e-7)
    rng = np.random.default_rng(1)
    lum = np.full((H, W), 0.3, np.float32)
    lum[:, 32:] = rng.random((H, 32)).astype(np.float32)
    out = local_std(lum, 4.0)
    assert out.shape == (H, W) and out.min() >= 0
    assert out[:, :10].max() < 1e-4
    assert out[:, 54:].mean() > 0.05


# ------------------------------------------------------------------- gradients
def test_sobel_vertical_edge():
    lum = np.zeros((H, W), np.float32)
    lum[:, 32:] = 1.0
    gx, gy = sobel_gradients(lum)
    assert gx.shape == gy.shape == (H, W)
    assert np.all(gy == 0)
    assert gx[10, 31] == pytest.approx(0.5) and gx[10, 32] == pytest.approx(0.5)
    assert gx[10, 10] == 0 and gx[10, 50] == 0
    assert gradient_orientation(gx[10, 31], gy[10, 31]) == pytest.approx(0.0)


def test_sobel_horizontal_edge_points_down():
    lum = np.zeros((H, W), np.float32)
    lum[24:, :] = 1.0
    gx, gy = sobel_gradients(lum)
    assert np.all(gx == 0) and gy[23, 10] == pytest.approx(0.5)
    assert gradient_orientation(gx[23, 10], gy[23, 10]) == pytest.approx(np.pi / 2)


def test_sobel_ramp_and_boundary():
    lum = np.tile(np.arange(W, dtype=np.float32), (H, 1))
    gx, _ = sobel_gradients(lum, "reflect")
    assert np.allclose(gx[:, 1:-1], 1.0)
    assert gx[0, 0] == pytest.approx(0.0)  # reflect: zero normal gradient at the border
    assert sobel_gradients(lum, "edge")[0][0, 0] == pytest.approx(0.5)
    flat = sobel_gradients(np.full((H, W), 0.5, np.float32))
    assert np.all(flat[0] == 0) and np.all(flat[1] == 0)


# --------------------------------------------------------------------- Gabor
def test_gabor_kernel_properties():
    cfg = GaborConfig()
    assert gabor_sigma(8.0, 1.0) == pytest.approx(0.5622 * 8, rel=1e-3)
    kernel = make_gabor_kernel(8.0, 0.0, cfg)
    radius = kernel_radius(8.0, cfg)
    assert kernel.shape == (2 * radius + 1,) * 2
    assert abs(kernel.sum()) < 1e-12
    # Orientation convention: theta = 0 varies along +x (columns), 90 deg along +y (rows).
    assert kernel[radius, radius + 1].imag > 0
    k90 = make_gabor_kernel(8.0, np.pi / 2, cfg)
    assert k90[radius + 1, radius].imag > 0
    assert abs(k90[radius, radius + 1].imag) < 1e-12


def test_gabor_output_shapes_and_constant():
    bank = GaborBank(GaborConfig())
    energy, mean = bank.energy_maps(np.full((H, W), 0.5, np.float32), stride=1)
    assert energy.shape == (8, 4, H, W) and mean.shape == (8, 4)
    assert energy.max() < 1e-5 and np.isfinite(energy).all()
    pooled, _ = bank.energy_maps(np.random.default_rng(0).random((H, W)), stride=8)
    assert pooled.shape == (8, 4, 6, 8)


@pytest.mark.parametrize("theta_deg, expected", [(0, 0), (45, 2), (90, 4), (135, 6)])
def test_gabor_orientation_selectivity(theta_deg, expected):
    bank = GaborBank(GaborConfig())
    energy, _ = bank.energy_maps(grating(theta_deg, 8.0), stride=1)
    per_orientation = energy[:, 1].mean(axis=(1, 2))
    assert int(per_orientation.argmax()) == expected
    assert per_orientation[expected] > 2 * np.median(per_orientation)


@pytest.mark.parametrize("wavelength, expected", [(4.0, 0), (8.0, 1), (16.0, 2)])
def test_gabor_frequency_selectivity(wavelength, expected):
    bank = GaborBank(GaborConfig())
    energy, _ = bank.energy_maps(grating(0, wavelength), stride=1)
    assert int(energy[0].mean(axis=(1, 2)).argmax()) == expected


def test_gabor_quadrature_energy_is_phase_invariant():
    bank = GaborBank(GaborConfig(), cache_kernel_ffts=False)
    energy, _ = bank.energy_maps(grating(0, 8.0, size=128), stride=1)
    center = energy[0, 1, 32:96, 32:96]
    assert center.std() / center.mean() < 0.1
    assert center.mean() == pytest.approx(0.2, rel=0.2)  # amplitude 0.4 -> about 0.4 / 2


# ----------------------------------------------------------------------- FFT
def test_fft_normalization_and_peak():
    rng = np.random.default_rng(2)
    noise = rng.random((H, W))
    power = fft_power_spectrum(noise, use_window=False)
    assert power.shape == (H, W) and power.sum() == pytest.approx(noise.var(), rel=1e-9)
    spectrum = fft_power_spectrum(grating(0, 16.0))
    peak = np.unravel_index(spectrum.argmax(), spectrum.shape)
    assert frequency_grid(64, 64)[peak] == pytest.approx(1 / 16)


@pytest.mark.parametrize("wavelength, band", [(64.0, 0), (16.0, 1), (4.0, 2)])
def test_fft_band_energy(wavelength, band):
    desc = extract_fft_features(grating(0, wavelength), FFTConfig())
    fractions = desc["band_power_fraction"]
    assert int(fractions.argmax()) == band and fractions[band] > 0.9
    assert fractions.sum() == pytest.approx(1.0)
    assert desc["radial_power"].shape == (32,) and desc["radial_freq"][-1] < 0.5


def test_fft_constant_image_and_noise_slope():
    desc = extract_fft_features(np.full((H, W), 0.5, np.float32), FFTConfig())
    assert float(desc["total_power"]) == 0.0
    assert np.isnan(desc["band_power_fraction"]).all()
    noise = extract_fft_features(np.random.default_rng(3).random((64, 64)), FFTConfig())
    assert abs(float(noise["spectral_slope"])) < 1.0


# ------------------------------------------------------ dimensions & stability
def test_all_families_output_dimensions_and_finite():
    config = tiny_config()
    bank = GaborBank(config.gabor)
    rng = np.random.default_rng(4)
    for lum in (rng.random((H, W)).astype(np.float32), np.zeros((H, W), np.float32),
                np.ones((H, W), np.float32)):
        expected = {
            "luminance": {"luminance": (H, W), "local_mean_luminance": (2, H, W)},
            "local_contrast": {"local_contrast": (2, 24, 32)},
            "gradients": {"grad_x": (24, 32), "grad_y": (24, 32), "grad_magnitude": (24, 32)},
            "gabor": {"gabor_energy": (8, 4, 12, 16)},
            "fft": {},
        }
        for family, shapes in expected.items():
            maps, scalars = extract_family(family, lum, config, bank)
            assert {k: v.shape for k, v in maps.items()} == shapes
            for value in maps.values():
                assert np.isfinite(value).all()
            if family != "fft":
                assert all(np.isfinite(v).all() for v in scalars.values())


# --------------------------------------------------------- coordinates & maps
def x_center_map(width: int, height: int, stride: int) -> FeatureMap:
    data = np.tile(np.arange(width) + 0.5, (height, 1)).astype(np.float32)
    return FeatureMap("xc", block_mean(data, stride), width, height, stride)


def test_sampling_pixel_centers_and_edge_hold():
    fmap = x_center_map(10, 6, 1)
    x = np.array([0.5, 3.2, 9.5, 0.2, 9.9])
    assert np.allclose(fmap.sample(x, np.full(5, 3.0)), [0.5, 3.2, 9.5, 0.5, 9.5])


def test_sampling_axis_convention():
    data = np.zeros((6, 10), np.float32)
    data[2, 7] = 1.0  # row 2 (y), column 7 (x)
    fmap = FeatureMap("m", data, 10, 6, 1)
    assert fmap.sample(7.5, 2.5) == pytest.approx(1.0)
    assert fmap.sample(7.9, 2.1, method="nearest") == pytest.approx(1.0)
    assert np.isnan(fmap.sample(2.5, 7.5))  # swapped x/y falls outside (H = 6)


def test_sampling_strided_with_partial_cell():
    fmap = x_center_map(10, 6, 4)
    assert fmap.data.shape == (2, 3)
    got = fmap.sample(np.array([5.0, 7.0, 9.8, 0.5]), np.full(4, 3.0))
    assert np.allclose(got, [5.0, 7.0, 9.0, 2.0])


def test_out_of_bounds_is_never_clipped():
    fmap = x_center_map(10, 6, 1)
    out = fmap.sample(np.array([-0.1, 10.1, 10.0, 0.0, np.nan]), np.full(5, 3.0))
    assert np.isnan(out[[0, 1, 4]]).all() and np.isfinite(out[[2, 3]]).all()
    with pytest.raises(ValueError):
        fmap.sample(-1.0, 3.0, out_of_bounds="raise")
    with pytest.raises(ValueError):
        fmap.sample(1.0, 7.0, out_of_bounds="raise")
    assert fmap.sample(np.zeros((2, 3)) + 1.0, np.zeros((2, 3)) + 1.0).shape == (2, 3)


def test_multichannel_sampling_and_full_resolution():
    data = np.stack([np.full((6, 10), v, np.float32) for v in (1, 2, 3)])
    assert FeatureMap("c", data, 10, 6, 1).sample([1.0, 2.0], [1.0, 2.0]).shape == (3, 2)
    fmap = x_center_map(10, 6, 4)
    full = fmap.to_full_resolution()
    assert full.shape == (6, 10) and full[3, 5] == pytest.approx(5.5)
    assert np.allclose(x_center_map(10, 6, 1).to_full_resolution(), x_center_map(10, 6, 1).data)
    with pytest.raises(ValueError):
        FeatureMap("bad", np.zeros((5, 5), np.float32), 10, 6, 1)


# ------------------------------------------------------ pipeline, cache, store
def test_pipeline_outputs_cache_and_store(tmp_path):
    make_project(tmp_path)
    config = tiny_config()
    first = run_extraction(tmp_path, config)
    assert (first.count("computed"), first.count("cached"), first.count("failed")) == (3, 0, 0)
    out = first.output_dir
    from src.image_features.feature_config import FAMILIES
    for family in FAMILIES:  # five original families plus the three newer ones
        assert (out / family / "img0.npz").is_file()
    assert not list(out.rglob("*.tmp"))
    index = pd.read_csv(out / "metadata" / "feature_index.csv")
    assert index.filter(like="_valid").all().all() and len(index) == 3
    assert len(pd.read_csv(out / "combined_features" / "global_descriptors.csv")) == 3
    assert (out / "metadata" / "extraction_config.json").is_file()

    stamp = (out / "gabor" / "img0.npz").stat().st_mtime_ns
    second = run_extraction(tmp_path, config)
    assert second.count("cached") == 3 and second.count("computed") == 0
    assert (out / "gabor" / "img0.npz").stat().st_mtime_ns == stamp

    changed = replace(config, contrast=ContrastConfig(sigmas=(3.0,), stride=2))
    third = run_extraction(tmp_path, changed, max_images=1)
    assert third.results[0].computed == ["local_contrast"]

    (out / "luminance" / "img1.npz").write_bytes(b"junk")
    fourth = run_extraction(tmp_path, changed)
    by_name = {r.image_name: r for r in fourth.results}
    assert by_name["img0.png"].status == "cached"
    assert by_name["img1.png"].computed == ["luminance", "local_contrast"]
    assert by_name["img2.png"].computed == ["local_contrast"]
    assert run_extraction(tmp_path, changed, force=True, families=("fft",)).count("computed") == 3

    # Store access and alignment with the original image.
    store = FeatureStore(out, changed)
    maps = store.load_maps("img0.png")
    assert {"luminance", "grad_x", "gabor_orientation_energy", "gabor_aggregate_energy"} <= set(maps)
    assert maps["gabor_orientation_energy"].data.shape == (8, 12, 16)
    prepared = prepare_luminance(tmp_path / "data/raw/stimuli/images/img0.png",
                                 changed.preprocessing)
    xs, ys = np.array([0.5, 10.5, 63.5]), np.array([0.5, 20.5, 47.5])
    expected = prepared.luminance[[0, 20, 47], [0, 10, 63]]
    assert np.allclose(store.sample("img0.png", "luminance", xs, ys), expected, atol=1e-3)
    angles = store.sample("img0.png", "grad_orientation", xs, ys)
    assert np.all(np.abs(angles) <= np.pi + 1e-9)
    with pytest.raises(StaleFeatureError):
        FeatureStore(out, replace(changed, contrast=ContrastConfig(sigmas=(5.0,)))).load_family(
            "img0.png", "local_contrast")
    check = alignment_check(store, "img0.png", tmp_path / "data/raw/stimuli/images/img0.png",
                            changed)
    assert check["luminance_max_abs_error"] < 2e-3
    assert check["grad_magnitude_max_abs_error"] < 2e-3
    assert check["luminance_fullres_correlation"] > 0.999
    report = validate_outputs(["img0.png", "img1.png"], out, changed)
    assert report["valid"].all()


def test_failures_are_reported_not_skipped(tmp_path):
    bad_rel = "data/raw/stimuli/images/bad.png"
    small_rel = "data/raw/stimuli/images/small.png"
    extra = (
        {"image_name": "ghost.png", "representative_path": "data/raw/stimuli/images/ghost.png",
         "number_of_matches": 1, "all_matching_paths": ""},
        {"image_name": "bad.png", "representative_path": bad_rel,
         "number_of_matches": 1, "all_matching_paths": bad_rel},
        {"image_name": "small.png", "representative_path": small_rel,
         "number_of_matches": 1, "all_matching_paths": small_rel},
    )
    make_project(tmp_path, n=1, extra_rows=extra)
    images = tmp_path / "data/raw/stimuli/images"
    (images / "bad.png").write_bytes(b"corrupt")
    Image.fromarray(np.zeros((8, 8), np.uint8)).save(images / "small.png")

    summary = run_extraction(tmp_path, tiny_config())
    assert (summary.count("computed"), summary.count("failed")) == (1, 3)
    failures = summary.failures().set_index("image_name")
    assert failures.loc["ghost.png", "error_type"] == "ImageLoadError"
    assert failures.loc["bad.png", "error_type"] == "ImageLoadError"
    assert failures.loc["small.png", "error_type"] == "ImageSizeError"
    errors = pd.read_csv(summary.output_dir / "metadata" / "errors.csv")
    assert set(errors["image_name"]) == {"ghost.png", "bad.png", "small.png"}
    assert not (summary.output_dir / "gabor" / "ghost.npz").exists()
    with pytest.raises(ManifestError):
        run_extraction(tmp_path, tiny_config(), image_names=["nope.png"])


# ---------------------------------------------------------------- configuration
def test_config_hash_scope_and_storage_estimate():
    base = FeatureConfig()
    changed = replace(base, contrast=ContrastConfig(sigmas=(8.0,)))
    assert base.family_hash("local_contrast") != changed.family_hash("local_contrast")
    assert base.family_hash("gabor") == changed.family_hash("gabor")
    assert base.family_hash("gabor") != replace(
        base, preprocessing=PreprocessingConfig(linearize_srgb=True)).family_hash("gabor")
    table = estimate_storage(base).set_index("family")
    assert table.loc["gabor", "maps_per_image"] == 32
    assert {"orientation_contrast", "center_surround", "local_fft"} <= set(table.index)
    assert table.loc["total", "gb_total"] > 0
    with pytest.raises(ValueError):
        GaborConfig(wavelengths_px=(1.0,))
