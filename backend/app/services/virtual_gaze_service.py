"""Render the shared feature-driven ranked virtual scanpath."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import zoom

from src.gaze_analysis.virtual_gaze_generation import generate_feature_driven_scanpath
from src.image_features.feature_config import FeatureConfig
from src.image_features.feature_maps import FeatureStore


def _map_for_saliency_grid(feature_map, target_shape: tuple[int, int]) -> np.ndarray:
    values = np.asarray(feature_map.to_full_resolution(), dtype=np.float32)
    if values.ndim > 2:
        values = np.nanmean(values.reshape((-1, *values.shape[-2:])), axis=0)
    if values.shape != target_shape:
        factors = (target_shape[0] / values.shape[0], target_shape[1] / values.shape[1])
        values = zoom(values, factors, order=1)
        values = values[:target_shape[0], :target_shape[1]]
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


def create_virtual_gaze(
    image_path: Path,
    output_dir: Path,
    saliency_array_path: Path,
    *,
    count: int = 8,
) -> dict:
    """Create a deterministic ranked path with feature-driven duration estimates."""
    saliency = np.load(saliency_array_path).astype(np.float32)
    with Image.open(image_path) as source:
        base = source.convert("RGB")
    width, height = base.size
    duration_features = _load_duration_feature_maps(image_path, output_dir, saliency.shape)
    records = generate_feature_driven_scanpath(
        saliency, width, height, count=count, feature_maps=duration_features
    )

    overlay = base.copy()
    draw = ImageDraw.Draw(overlay, "RGBA")
    font = ImageFont.load_default()
    coords = [(p["x"], p["y"]) for p in records]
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

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    overlay_name = "virtual_gaze_scanpath.png"
    overlay.save(output_dir / overlay_name, format="PNG")
    payload = {
        "method": "equal-weight saliency local-maximum ranking with non-maximum suppression",
        "duration_method": "fixed feature-driven relative dwell-time heuristic",
        "duration_components": [
            "saliency strength", "peak prominence", "local feature complexity",
            "shortest-wavelength Gabor / high-band local-FFT energy", "local peak isolation",
        ],
        "duration_bounds_ms": [180.0, 500.0],
        "duration_feature_fields_used": sorted(duration_features),
        "interpretation": (
            "Feature-driven ranked virtual scanpath with estimated relative dwell times; "
            "not measured human gaze and not a validated prediction of individual gaze order or duration."
        ),
        "image_width": width,
        "image_height": height,
        "fixations": records,
    }
    (output_dir / "virtual_gaze_fixations.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    return {
        "virtual_gaze_map": overlay_name,
        "virtual_fixations": records,
        "virtual_gaze_method": payload["method"],
        "virtual_gaze_note": payload["interpretation"],
        "virtual_duration_method": payload["duration_method"],
    }
