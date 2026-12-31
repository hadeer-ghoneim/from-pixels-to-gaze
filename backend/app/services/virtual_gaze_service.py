"""Render feature-only, center-only, and combined virtual scanpath variants."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import zoom

from src.gaze_analysis.virtual_gaze_generation import generate_feature_driven_scanpath
from src.image_features.feature_config import FeatureConfig
from src.image_features.feature_maps import FeatureStore

CENTER_WEIGHT = 0.15
VARIANT_COUNTS = {
    "feature_only": 12,
    "center_only": 4,
    "combined_feature_center": 16,
}
CENTER_ONLY_NMS_RADIUS_FRACTION = 0.16
VARIANTS = {
    "feature_only": "Feature-only (no center prior)",
    "center_only": "Center prior only",
    "combined_feature_center": "Combined feature + center prior",
}


def _map_for_saliency_grid(feature_map, target_shape: tuple[int, int]) -> np.ndarray:
    values = np.asarray(feature_map.to_full_resolution(), dtype=np.float32)
    if values.ndim > 2:
        values = np.nanmean(values.reshape((-1, *values.shape[-2:])), axis=0)
    if values.shape != target_shape:
        factors = (target_shape[0] / values.shape[0], target_shape[1] / values.shape[1])
        values = zoom(values, factors, order=1)[:target_shape[0], :target_shape[1]]
    return values


def _load_duration_feature_maps(image_path: Path, output_dir: Path, target_shape: tuple[int, int]) -> dict[str, np.ndarray]:
    feature_dir = Path(output_dir) / "research_features"
    store = FeatureStore(feature_dir, config=FeatureConfig())
    maps = store.load_maps(Path(image_path).name)
    aliases = {
        "local_contrast": ("local_contrast",),
        "grad_magnitude": ("grad_magnitude",),
        "gabor_frequency_energy": ("gabor_frequency_energy",),
        "local_fft_band_fraction": ("local_fft_band_fraction",),
        "local_fft_band_rms": ("local_fft_band_rms",),
    }
    result = {}
    for output_name, candidates in aliases.items():
        for key in candidates:
            if key in maps:
                result[output_name] = _map_for_saliency_grid(maps[key], target_shape)
                break
    return result


def _draw_scanpath(base: Image.Image, records: list[dict], destination: Path) -> None:
    overlay = base.copy()
    draw = ImageDraw.Draw(overlay, "RGBA")
    font = ImageFont.load_default()
    coords = [(p["x"], p["y"]) for p in records]
    width, height = base.size
    if len(coords) > 1:
        draw.line(coords, fill=(0, 108, 102, 225), width=max(3, width // 420), joint="curve")
        for (x1, y1), (x2, y2) in zip(coords, coords[1:]):
            dx, dy = x2 - x1, y2 - y1
            length = max((dx * dx + dy * dy) ** 0.5, 1.0)
            ux, uy = dx / length, dy / length
            px, py = -uy, ux
            size = max(7, width // 110)
            tipx, tipy = x2 - ux * size * 1.8, y2 - uy * size * 1.8
            draw.polygon(
                [(tipx, tipy),
                 (tipx - ux * size + px * size * .65, tipy - uy * size + py * size * .65),
                 (tipx - ux * size - px * size * .65, tipy - uy * size - py * size * .65)],
                fill=(0, 108, 102, 235),
            )
    radius = max(10, min(width, height) // 38)
    for point in records:
        x, y = point["x"], point["y"]
        draw.ellipse((x-radius-3, y-radius-3, x+radius+3, y+radius+3),
                     fill=(255, 255, 255, 220), outline=(0, 108, 102, 245), width=3)
        draw.ellipse((x-radius, y-radius, x+radius, y+radius),
                     fill=(217, 130, 69, 230), outline=(255, 255, 255, 255), width=2)
        label = str(point["index"])
        bbox = draw.textbbox((0, 0), label, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        draw.text((x - tw / 2, y - th / 2 - 1), label, fill=(255, 255, 255, 255), font=font)
    destination.parent.mkdir(parents=True, exist_ok=True)
    overlay.save(destination, format="PNG")


def create_virtual_gaze(image_path: Path, output_dir: Path, saliency_array_path: Path) -> dict:
    """Create 12/4/16-point scanpaths; center bias changes spatial selection, not dwell."""
    output_dir = Path(output_dir)
    combined = np.load(saliency_array_path).astype(np.float32)
    feature_only_path = output_dir / "feature_only_saliency_raw.npy"
    center_prior_path = output_dir / "gaussian_center_prior_raw.npy"
    if not feature_only_path.is_file() or not center_prior_path.is_file():
        raise FileNotFoundError("Feature-only and Gaussian center-prior arrays are required for scanpath ablations.")
    feature_only = np.load(feature_only_path).astype(np.float32)
    center_only = np.load(center_prior_path).astype(np.float32)
    if feature_only.shape != combined.shape or center_only.shape != combined.shape:
        raise ValueError("Feature-only, center-only, and combined saliency maps must share one grid.")

    with Image.open(image_path) as source:
        base = source.convert("RGB")
    width, height = base.size
    duration_features = _load_duration_feature_maps(image_path, output_dir, feature_only.shape)
    maps = {"feature_only": feature_only, "center_only": center_only, "combined_feature_center": combined}
    variants: dict[str, dict] = {}
    for variant, saliency in maps.items():
        records = generate_feature_driven_scanpath(
            saliency, width, height, count=VARIANT_COUNTS[variant],
            feature_maps=duration_features,
            # Hold dwell-time estimation independent of center-prior strength.
            duration_saliency_map=feature_only,
            candidate_mode="dense" if variant == "center_only" else "local_maxima",
            nms_radius_fraction=(
                CENTER_ONLY_NMS_RADIUS_FRACTION if variant == "center_only" else 0.055
            ),
        )
        filename = f"virtual_gaze_scanpath_{variant}.png"
        _draw_scanpath(base, records, output_dir / filename)
        variants[variant] = {"label": VARIANTS[variant], "map": filename, "fixations": records}

    payload = {
        "method": (
            "feature-only 12 points, center-only 4 Gaussian-prior samples, "
            "combined 16 points (85% feature + 15% Gaussian center prior)"
        ),
        "target_fixations_by_variant": VARIANT_COUNTS,
        "center_only_nms_radius_fraction": CENTER_ONLY_NMS_RADIUS_FRACTION,
        "center_prior": {"type": "Gaussian spatial prior", "center_weight": CENTER_WEIGHT,
                         "sigma_fraction_of_half_diagonal": 0.25, "learned_from_human_fixations": False},
        "duration_method": "same fixed feature-driven relative dwell-time heuristic across all spatial variants; center prior does not enter duration estimation",
        "duration_feature_fields_used": sorted(duration_features),
        "interpretation": ("Feature-driven ranked virtual scanpaths with heuristic relative dwell-time estimates; "
                           "not measured human gaze or validated predictions of individual gaze order or duration."),
        "image_width": width, "image_height": height, "variants": variants,
    }
    (output_dir / "virtual_gaze_variants.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    combined_variant = variants["combined_feature_center"]
    return {
        "virtual_gaze_map": combined_variant["map"],
        "virtual_fixations": combined_variant["fixations"],
        "virtual_gaze_variants": variants,
        "virtual_gaze_method": payload["method"],
        "virtual_gaze_note": payload["interpretation"],
        "virtual_duration_method": payload["duration_method"],
    }
