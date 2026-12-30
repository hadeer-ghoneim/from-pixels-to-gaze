"""Checks of saved feature files and synthetic-pattern validation of the extractors.

* `validate_family_file` / `validate_outputs`: shapes, ranges, finiteness (NaN is
  allowed only where a family uses it on purpose) and NaN-pattern consistency.
* `alignment_check` / `alignment_check_contextual`: compare saved maps with values
  recomputed from the image.
* `run_synthetic_validation`: patterns with known expected behavior (constants,
  edges, blobs, gratings, half-image gratings, pop-out) for the new families.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .contrast_features import center_surround_fullres, extract_center_surround_features
from .color_features import extract_color_features
from .feature_config import (
    FAMILIES, CenterSurroundConfig, FeatureConfig, LocalFFTConfig,
    OrientationContrastConfig,
)
from .feature_maps import (
    FAMILY_ARRAYS, NAN_ALLOWED_FAMILIES, FeatureMap, FeatureStore, family_path,
    output_is_current,
)
from .fft_features import local_band_bin_counts, local_fft_features
from .gabor_features import GaborBank
from .gradient_features import gradient_magnitude, sobel_gradients
from .image_preprocessing import block_mean, prepare_image, prepare_luminance
from .orientation_contrast import extract_orientation_contrast_features

RANGE_TOLERANCE = 2e-3  # float16 rounding headroom

# (lower, upper) bounds of each stored map; None means unbounded.
VALUE_RANGES: dict[str, tuple[float | None, float | None]] = {
    "luminance": (0.0, 1.0), "local_mean_luminance": (0.0, 1.0),
    "local_contrast": (0.0, None), "grad_magnitude": (0.0, None), "gabor_energy": (0.0, None),
    "dog_abs": (0.0, None), "cs_contrast_center": (0.0, None), "cs_contrast_surround": (0.0, None),
    "oc_l1": (0.0, 1.0), "oc_angle_diff_deg": (0.0, 90.0),
    "oc_coherence_center": (0.0, 1.0), "oc_coherence_surround": (0.0, 1.0),
    "local_fft_band_rms": (0.0, None), "local_fft_total_rms": (0.0, None),
    "local_fft_inside_fraction": (0.0, 1.0),
    "color_chroma": (0.0, None), "color_contrast_rg": (0.0, None),
    "color_contrast_by": (0.0, None), "color_contrast": (0.0, None),
}


def _range_problems(key: str, values: np.ndarray) -> list[str]:
    lower, upper = VALUE_RANGES.get(key, (None, None))
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return []
    lo, hi = float(finite.min()), float(finite.max())
    problems = []
    if lower is not None and lo < lower - RANGE_TOLERANCE:
        problems.append(f"{key}: negative values (min {lo:.4g})" if lower == 0 and upper is None
                        else f"{key}: range [{lo:.4f}, {hi:.4f}] outside [{lower}, {upper}]")
    if upper is not None and hi > upper * (1 + 1e-3) + RANGE_TOLERANCE:
        problems.append(f"{key}: range [{lo:.4f}, {hi:.4f}] outside [{lower}, {upper}]")
    return problems


def _nan_pattern_problems(family: str, data: "np.lib.npyio.NpzFile", config: FeatureConfig) -> list[str]:
    problems: list[str] = []
    if family == "local_fft":
        band = data["local_fft_band_rms"].astype(np.float32)
        valid = data["band_valid"]
        sizes = data["window_sizes"]
        counts = data["band_bin_counts"]
        edges = config.local_fft.band_edges
        for k, ws in enumerate(sizes):
            expected = local_band_bin_counts(int(ws), edges)
            if not np.array_equal(counts[k], expected):
                problems.append(f"local_fft: bin counts for window {ws} differ from recomputed")
            if not np.array_equal(valid[k], (expected >= config.local_fft.min_bins_per_band)):
                problems.append(f"local_fft: validity flags for window {ws} inconsistent")
            for b in range(3):
                nan_all = bool(np.isnan(band[k, b]).all())
                nan_any = bool(np.isnan(band[k, b]).any())
                if valid[k, b] and nan_any:
                    problems.append(f"local_fft: valid band ({ws}, {b}) contains NaN")
                if not valid[k, b] and not nan_all:
                    problems.append(f"local_fft: invalid band ({ws}, {b}) is not all NaN")
        for key in ("local_fft_total_rms", "local_fft_inside_fraction"):
            if np.isnan(data[key].astype(np.float32)).any():
                problems.append(f"{key}: unexpected NaN")
    if family == "orientation_contrast":
        masks = [np.isfinite(data[k][:, 0].astype(np.float32)) for k in
                 ("oc_l1", "oc_angle_diff_deg", "oc_coherence_center",
                  "oc_coherence_surround", "oc_energy_contrast")]
        if any(not np.array_equal(masks[0], m) for m in masks[1:]):
            problems.append("orientation_contrast: pooled NaN masks differ between measures")
        measured = masks[0].reshape(masks[0].shape[0], -1).mean(axis=1)
        if not np.allclose(measured, data["valid_fraction"], atol=1e-3):
            problems.append("orientation_contrast: valid_fraction disagrees with maps")
    return problems


def validate_family_file(
    path: str | Path, family: str, config: FeatureConfig,
    expected_size: tuple[int, int] | None = None,
) -> list[str]:
    """Problems found in one family file (empty list means valid)."""
    ok, reason = output_is_current(path, family, config)
    if not ok:
        return [f"not current: {reason}"]
    problems: list[str] = []
    with np.load(path, allow_pickle=False) as data:
        width, height = int(data["image_width"]), int(data["image_height"])
        if expected_size is not None and (width, height) != tuple(expected_size):
            problems.append(f"stored size {(width, height)} != expected {tuple(expected_size)}")
        stride = int(data["stride"])
        for key in FAMILY_ARRAYS[family]["maps"]:
            try:
                fmap = FeatureMap(key, data[key], width, height, stride)
            except ValueError as exc:
                problems.append(str(exc))
                continue
            values = fmap.data.astype(np.float32)
            if family in NAN_ALLOWED_FAMILIES:
                if np.isinf(values).any():
                    problems.append(f"{key}: infinite values")
                    continue
            elif not np.isfinite(values).all():
                problems.append(f"{key}: non-finite values")
                continue
            problems.extend(_range_problems(key, values))
        if family == "color":
            if data["space"].item() not in ("cone_opponent", "lab"):
                problems.append("color: unknown opponent color space")
            if not np.isfinite(data["global_mean_color_contrast"]).all():
                problems.append("color: non-finite global color contrast")
            achromatic = float(data["achromatic_fraction"])
            if not 0.0 <= achromatic <= 1.0:
                problems.append("color: achromatic_fraction outside [0, 1]")
        if family == "fft":
            fractions = data["band_power_fraction"]
            if np.isfinite(fractions).all() and abs(float(fractions.sum()) - 1) > 1e-6:
                problems.append("fft band fractions do not sum to 1")
        problems.extend(_nan_pattern_problems(family, data, config))
    return problems


def validate_outputs(
    names: list[str], output_dir: str | Path, config: FeatureConfig,
    families: tuple[str, ...] = FAMILIES,
) -> pd.DataFrame:
    """One row per (image, family) with a status and any problems."""
    rows = []
    for name in names:
        for family in families:
            path = family_path(output_dir, family, name)
            problems = validate_family_file(path, family, config, config.preprocessing.expected_size)
            rows.append({
                "image_name": name, "family": family,
                "valid": not problems, "problems": "; ".join(problems),
            })
    return pd.DataFrame(rows)


def alignment_check(
    store: FeatureStore, image_name: str, image_path: str | Path, config: FeatureConfig
) -> dict[str, float]:
    """Compare saved maps with values recomputed from the image.

    Block-grid errors should be at float16 rounding level. The full-resolution
    correlation with the original luminance would drop sharply if a map were
    transposed, flipped or shifted.
    """
    prepared = prepare_luminance(image_path, config.preprocessing)
    maps = store.load_maps(image_name, ("luminance", "gradients"))
    lum_map, mag_map = maps["luminance"], maps["grad_magnitude"]
    if (lum_map.image_width, lum_map.image_height) != (prepared.width, prepared.height):
        raise ValueError("Stored image size differs from the image on disk")

    expected_lum = block_mean(prepared.luminance, lum_map.stride)
    gx, gy = sobel_gradients(prepared.luminance, config.preprocessing.boundary)
    expected_mag = block_mean(gradient_magnitude(gx, gy), mag_map.stride)
    full = lum_map.to_full_resolution()
    corr = np.corrcoef(full.ravel(), prepared.luminance.ravel())[0, 1]
    return {
        "luminance_max_abs_error": float(np.abs(lum_map.data.astype(np.float32) - expected_lum).max()),
        "grad_magnitude_max_abs_error": float(
            np.abs(mag_map.data.astype(np.float32) - expected_mag).max()),
        "luminance_fullres_correlation": float(corr),
    }


def alignment_check_contextual(
    store: FeatureStore, image_name: str, image_path: str | Path, config: FeatureConfig
) -> dict[str, float]:
    """Recompute the newer families and report the maximum absolute error vs the stored maps.

    Only families that have current files for this image are checked.
    """
    prepared = prepare_luminance(image_path, config.preprocessing)
    available = store.available_families(image_name)
    boundary = config.preprocessing.boundary
    out: dict[str, float] = {}
    if "color" in available:
        color_image = prepare_image(image_path, config.preprocessing, keep_rgb=True)
        maps, _ = extract_color_features(
            color_image.rgb, config.color, config.preprocessing.boundary
        )
        stored, _ = store.load_family(image_name, "color")
        errors = []
        for key, value in maps.items():
            diff = np.abs(stored[key].data.astype(np.float32) - value)
            finite = diff[np.isfinite(diff)]
            if finite.size:
                errors.append(float(finite.max()))
        out["color_max_abs_error"] = max(errors) if errors else float("nan")
    if "center_surround" in available:
        maps, _ = extract_center_surround_features(prepared.luminance, config.center_surround, boundary)
        stored, _ = store.load_family(image_name, "center_surround")
        out["center_surround_max_abs_error"] = max(
            float(np.abs(stored[k].data.astype(np.float32) - v).max()) for k, v in maps.items())
    if "local_fft" in available:
        maps, _ = local_fft_features(prepared.luminance, config.local_fft, boundary)
        stored, _ = store.load_family(image_name, "local_fft")
        out["local_fft_max_abs_error"] = max(
            float(np.nanmax(np.abs(stored[k].data.astype(np.float32) - v))) for k, v in maps.items())
    if "orientation_contrast" in available and "gabor" in available:
        gabor, scalars = store.load_family(image_name, "gabor")
        maps, _ = extract_orientation_contrast_features(
            gabor["gabor_energy"].data.astype(np.float32), scalars["orientations_deg"],
            config.gabor.stride, config.orientation_contrast, boundary)
        stored, _ = store.load_family(image_name, "orientation_contrast")
        out["orientation_contrast_max_abs_error"] = max(
            float(np.nanmax(np.abs(stored[k].data.astype(np.float32) - v))) for k, v in maps.items())
    return out


def summarize_ranges(store: FeatureStore, image_name: str) -> pd.DataFrame:
    """Shape, stride and value range of every stored and derived map for an image."""
    rows = []
    for name, fmap in store.load_maps(image_name).items():
        values = fmap.data.astype(np.float32)
        finite = values[np.isfinite(values)]
        rows.append({
            "map": name, "shape": tuple(values.shape), "stride": fmap.stride,
            "image_size": (fmap.image_width, fmap.image_height),
            "nan_fraction": float(np.isnan(values).mean()),
            "min": float(finite.min()) if finite.size else np.nan,
            "mean": float(finite.mean()) if finite.size else np.nan,
            "max": float(finite.max()) if finite.size else np.nan,
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------- synthetic validation
def _grating(theta_deg: float, wavelength: float, shape: tuple[int, int], amplitude: float = 0.4):
    y, x = np.mgrid[0:shape[0], 0:shape[1]].astype(np.float64)
    t = np.deg2rad(theta_deg)
    return (0.5 + amplitude * np.cos(2 * np.pi * (x * np.cos(t) + y * np.sin(t)) / wavelength)
            ).astype(np.float32)


def run_synthetic_validation(config: FeatureConfig | None = None) -> pd.DataFrame:
    """Run patterns with known expected behavior; returns check / passed / detail.

    Uses small copies of the configured parameters so it runs in seconds. It never
    changes any configuration or output.
    """
    config = config or FeatureConfig()
    boundary = config.preprocessing.boundary
    rows: list[dict[str, object]] = []

    def check(name: str, passed: bool, detail: str) -> None:
        rows.append({"check": name, "passed": bool(passed), "detail": detail})

    cs_cfg = CenterSurroundConfig(scales_px=((4.0, 12.0), (8.0, 24.0)), stride=1)
    lf_cfg = LocalFFTConfig(window_sizes=(32, 64, 128), hop_px=16)

    # --- center-surround ---------------------------------------------------
    flat = np.full((96, 128), 0.4, dtype=np.float32)
    maps = center_surround_fullres(flat, cs_cfg, boundary)
    worst = max(float(np.abs(v).max()) for v in maps.values())
    check("center_surround: constant image gives zero everywhere (incl. borders)", worst < 1e-6,
          f"max |value| = {worst:.2e}")

    y, x = np.mgrid[0:120, 0:160].astype(np.float64)
    x0, y0 = 100.0, 60.0
    blob = (0.2 + 0.6 * np.exp(-(((x + 0.5) - x0) ** 2 + ((y + 0.5) - y0) ** 2) / (2 * 4.0 ** 2))
            ).astype(np.float32)
    maps = center_surround_fullres(blob, cs_cfg, boundary)
    dog = FeatureMap("dog", maps["dog_signed"], 160, 120, 1)
    peak = np.unravel_index(np.argmax(maps["dog_signed"][0]), maps["dog_signed"][0].shape)
    check("center_surround: bright blob gives a positive DoG peak at the blob location",
          dog.sample(x0, y0)[0] > 0.05 and abs(peak[1] + 0.5 - x0) <= 1 and abs(peak[0] + 0.5 - y0) <= 1,
          f"peak at (x={peak[1] + 0.5}, y={peak[0] + 0.5}), expected ({x0}, {y0})")
    check("center_surround: DoG vanishes far from the blob",
          abs(float(dog.sample(20.0, 20.0)[0])) < 1e-3, f"value {float(dog.sample(20.0, 20.0)[0]):.2e}")
    check("center_surround: dog_abs equals |dog_signed|",
          np.allclose(maps["dog_abs"], np.abs(maps["dog_signed"])), "elementwise")

    edge = np.zeros((96, 128), dtype=np.float32)
    edge[:, 64:] = 1.0
    maps = center_surround_fullres(edge, cs_cfg, boundary)
    check("center_surround: signed DoG is positive on the bright side and negative on the dark side of an edge",
          maps["dog_signed"][0, 48, 68] > 0.05 and maps["dog_signed"][0, 48, 59] < -0.05,
          f"bright {maps['dog_signed'][0, 48, 68]:.3f}, dark {maps['dog_signed'][0, 48, 59]:.3f}")

    rng = np.random.default_rng(0)
    patch = np.full((160, 160), 0.5, dtype=np.float32)
    patch[68:92, 68:92] = np.clip(0.5 + 0.2 * rng.normal(size=(24, 24)), 0, 1)
    # Surround inner radius (3 * 4 = 12 px) equals the patch half-size, so the annulus
    # lies mostly outside the 24 px patch.
    maps = center_surround_fullres(
        patch, CenterSurroundConfig(scales_px=((4.0, 20.0),), inner_radius_factor=3.0, stride=1),
        boundary)
    c, s_ = maps["cs_contrast_center"][0], maps["cs_contrast_surround"][0]
    check("center_surround: small textured patch has more center than surround contrast at its middle",
          c[80, 80] > 2 * s_[80, 80] and c[10, 10] < 1e-6 and s_[10, 10] < 1e-6,
          f"center {c[80, 80]:.3f}, surround {s_[80, 80]:.3f}, background {c[10, 10]:.1e}")

    # --- local FFT -------------------------------------------------------------
    shape = (192, 256)
    maps, sc = local_fft_features(np.full(shape, 0.5, dtype=np.float32), lf_cfg, boundary)
    band = maps["local_fft_band_rms"]
    valid = sc["band_valid"].astype(bool)
    check("local_fft: constant image gives zero RMS in valid bands and NaN in invalid bands",
          all(np.nanmax(band[k, b]) < 1e-9 if valid[k, b] else np.isnan(band[k, b]).all()
              for k in range(3) for b in range(3)), f"validity {valid.tolist()}")
    check("local_fft: the 32 px low band is invalid and flagged (never zero)",
          (not valid[0, 0]) and np.isnan(band[0, 0]).all() and valid[1:].all(),
          f"bin counts {sc['band_bin_counts'].tolist()}")

    for wavelength, expected_band in ((64.0, 0), (16.0, 1), (4.0, 2)):
        maps, sc = local_fft_features(_grating(0.0, wavelength, shape), lf_cfg, boundary)
        ok = True
        detail = []
        for k, ws in enumerate((32, 64, 128)):
            if not sc["band_valid"][k, expected_band]:
                continue
            values = maps["local_fft_band_rms"][k, :, 6, 8]  # an interior window
            share = values[expected_band] ** 2 / np.nansum(values ** 2)
            ok &= bool(share > 0.9)
            detail.append(f"w{ws}: {share:.2f}")
        check(f"local_fft: wavelength {wavelength:g} px grating is dominated by its band",
              ok, ", ".join(detail))

    maps, sc = local_fft_features(_grating(0.0, 16.0, shape), lf_cfg, boundary)
    check("local_fft: grating of amplitude 0.4 has mid-band RMS 0.4/sqrt(2) in a 64 px window",
          abs(float(maps["local_fft_band_rms"][1, 1, 6, 8]) - 0.4 / np.sqrt(2)) < 0.01,
          f"{float(maps['local_fft_band_rms'][1, 1, 6, 8]):.4f} vs {0.4 / np.sqrt(2):.4f}")

    half = _grating(0.0, 16.0, shape)
    half[:, 128:] = 0.5
    maps, _ = local_fft_features(half, lf_cfg, boundary)
    mid = FeatureMap("m", maps["local_fft_band_rms"][1, 1], shape[1], shape[0], 16)
    left, right = float(mid.sample(40.0, 96.0)), float(mid.sample(216.0, 96.0))
    xs = np.arange(8.0, 248.0, 1.0)
    profile = mid.sample(xs, np.full(xs.shape, 96.0))
    crossing = float(xs[np.argmax(profile < profile.max() / 2)])
    check("local_fft: spatial alignment - grating in the left half only, transition near x = 128",
          left > 0.2 and right < 0.02 and abs(crossing - 128) <= 32 + 4,
          f"left {left:.3f}, right {right:.3f}, half-height crossing at x = {crossing:.0f}")

    maps, _ = local_fft_features(np.full(shape, 0.5, dtype=np.float32), lf_cfg, boundary)
    inside = maps["local_fft_inside_fraction"][1]
    check("local_fft: border windows are flagged (inside fraction < 1 at corners, 1 in the interior)",
          inside[0, 0] < 0.5 and inside[6, 8] == 1.0, f"corner {inside[0, 0]:.2f}, interior {inside[6, 8]:.2f}")

    # --- orientation contrast ------------------------------------------------
    zero_maps, _ = extract_orientation_contrast_features(
        np.zeros((8, 4, 12, 12)), np.arange(8) * 22.5, 8, OrientationContrastConfig(), boundary)
    check("orientation_contrast: zero energy gives NaN (not zero) without raising",
          all(np.isnan(v).all() for v in zero_maps.values()), "all maps NaN")

    bank = GaborBank(config.gabor, boundary)
    image = _grating(0.0, 8.0, (192, 192))
    image[80:112, 80:112] = _grating(90.0, 8.0, (192, 192))[80:112, 80:112]
    energy, _ = bank.energy_maps(image, stride=4)
    maps, _ = extract_orientation_contrast_features(
        energy, bank.thetas_deg, 4,
        OrientationContrastConfig(scales_px=((4.0, 16.0),), inner_radius_factor=4.0), boundary)
    angle = maps["oc_angle_diff_deg"][0, 0]
    check("orientation_contrast: orthogonal pop-out patch gives a large angle difference only at the patch",
          angle[24, 24] > 80 and angle[10, 10] < 1, f"center {angle[24, 24]:.1f} deg, far {angle[10, 10]:.2f} deg")

    # --- numerical stability on extreme inputs -----------------------------------
    stable = True
    for name, img in (("zeros", np.zeros(shape, np.float32)), ("ones", np.ones(shape, np.float32)),
                      ("noise", np.random.default_rng(1).random(shape).astype(np.float32))):
        cs, _ = extract_center_surround_features(img, cs_cfg, boundary)
        lf, _ = local_fft_features(img, lf_cfg, boundary)
        stable &= all(np.isfinite(v).all() for v in cs.values())
        stable &= not np.isinf(lf["local_fft_band_rms"]).any()
        stable &= np.isfinite(lf["local_fft_total_rms"]).all()
    check("numerical stability: zeros, ones and noise give finite values", stable, "no inf or unexpected NaN")
    return pd.DataFrame(rows)
