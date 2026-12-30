"""Optional exact-stimulus COCO-FreeView ground-truth overlay."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw


def create_ground_truth_overlay(
    original_image_path: Path,
    original_filename: str,
    output_dir: Path,
    *,
    project_root: Path,
) -> str | None:
    """Render recorded fixations only after exact stimulus pixel matching.

    Matching by filename alone is not sufficient: uploaded RGB pixels and the
    manifest-resolved COCO-FreeView stimulus must have identical dimensions and
    pixel values. Missing data or a mismatch simply returns None.
    """
    project_root = Path(project_root)
    fixation_path = project_root / "data/raw/fixations/COCOFreeView_fixations_trainval.json"
    manifest_path = project_root / "data/processed/image_manifest.csv"
    if not fixation_path.is_file() or not manifest_path.is_file():
        return None

    try:
        manifest = pd.read_csv(manifest_path)
        match = manifest.loc[manifest["image_name"].astype(str) == str(original_filename)]
        if match.empty:
            return None
        stimulus_path = Path(str(match.iloc[0]["resolved_path"]))
        if not stimulus_path.is_absolute():
            stimulus_path = project_root / stimulus_path
        if not stimulus_path.is_file():
            return None
        with Image.open(original_image_path) as uploaded, Image.open(stimulus_path) as stimulus:
            uploaded_rgb = np.asarray(uploaded.convert("RGB"))
            stimulus_rgb = np.asarray(stimulus.convert("RGB"))
        if uploaded_rgb.shape != stimulus_rgb.shape or not np.array_equal(uploaded_rgb, stimulus_rgb):
            return None
        records = json.loads(fixation_path.read_text(encoding="utf-8"))
        if not isinstance(records, list):
            return None
    except (OSError, ValueError, KeyError, TypeError, pd.errors.ParserError):
        return None

    width, height = uploaded_rgb.shape[1], uploaded_rgb.shape[0]
    trials = []
    for record in records:
        if not isinstance(record, dict):
            continue
        if str(record.get("name", "")) != str(original_filename):
            continue
        if str(record.get("condition", "")).lower() != "freeview":
            continue
        xs = np.asarray(record.get("X", []), dtype=float)
        ys = np.asarray(record.get("Y", []), dtype=float)
        if len(xs) != len(ys):
            continue
        valid = (np.isfinite(xs) & np.isfinite(ys) & (xs >= 0) & (xs < width)
                 & (ys >= 0) & (ys < height))
        if valid.any():
            trials.append((str(record.get("subject", "unknown")), np.column_stack([xs[valid], ys[valid]])))
    if not trials:
        return None

    image = Image.fromarray(uploaded_rgb, mode="RGB")
    draw = ImageDraw.Draw(image, "RGBA")
    palette = [
        (37, 99, 235, 210), (220, 38, 38, 210), (5, 150, 105, 210),
        (124, 58, 237, 210), (217, 119, 6, 210), (8, 145, 178, 210),
    ]
    radius = max(4, min(width, height) // 180)
    for trial_index, (_, points) in enumerate(trials):
        color = palette[trial_index % len(palette)]
        coords = [(int(round(x)), int(round(y))) for x, y in points]
        if len(coords) > 1:
            draw.line(coords, fill=color, width=max(2, radius // 2))
        for x, y in coords:
            draw.ellipse((x-radius, y-radius, x+radius, y+radius),
                         fill=color, outline=(255, 255, 255, 220), width=1)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    filename = "recorded_human_fixations.png"
    image.save(output_dir / filename, format="PNG")
    return filename
