"""Deterministic, saliency-driven virtual gaze simulation.

These points are illustrative computational samples, not measured human gaze or
validated predictions of a particular observer.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter


def _select_fixations(saliency: np.ndarray, *, count: int = 8) -> list[tuple[int, int, float]]:
    values = np.asarray(saliency, dtype=np.float32)
    finite = np.isfinite(values)
    if values.ndim != 2 or not finite.any():
        raise ValueError("Integrated saliency map is empty or invalid.")
    lo = float(np.nanmin(values[finite]))
    hi = float(np.nanmax(values[finite]))
    clean = np.where(finite, values, lo)
    if hi > lo:
        clean = np.clip((clean - lo) / (hi - lo), 0.0, 1.0)
    else:
        clean = np.zeros_like(clean)
    smooth = gaussian_filter(clean, sigma=1.15)
    smooth_max = float(np.max(smooth))
    if smooth_max > 0:
        smooth = smooth / smooth_max
    h, w = smooth.shape
    # Inhibition-of-return: after selecting a location, reduce nearby scores so
    # subsequent points explore other salient regions instead of clustering.
    yy, xx = np.mgrid[0:h, 0:w]
    suppression = np.ones_like(smooth)
    radius = max(3.0, min(h, w) * 0.055)
    selected: list[tuple[int, int, float]] = []
    for _ in range(max(1, min(int(count), 20))):
        score = smooth * suppression
        # First point is the strongest saliency peak; later points balance
        # saliency with spatial novelty through the inhibition field.
        idx = int(np.argmax(score))
        y, x = np.unravel_index(idx, score.shape)
        strength = float(np.clip(smooth[y, x], 0.0, 1.0))
        selected.append((int(x), int(y), strength))
        distance2 = (xx - x) ** 2 + (yy - y) ** 2
        suppression *= (1.0 - 0.92 * np.exp(-distance2 / (2.0 * radius * radius)))
    return selected


def create_virtual_gaze(
    image_path: Path,
    output_dir: Path,
    saliency_array_path: Path,
    *,
    count: int = 8,
) -> dict:
    """Create numbered virtual fixations and a connected scanpath overlay."""
    saliency = np.load(saliency_array_path).astype(np.float32)
    with Image.open(image_path) as source:
        base = source.convert("RGB")
    width, height = base.size
    grid_h, grid_w = saliency.shape
    points = _select_fixations(saliency, count=count)

    records = []
    for index, (gx, gy, strength) in enumerate(points, start=1):
        x = int(round((gx + 0.5) * width / grid_w))
        y = int(round((gy + 0.5) * height / grid_h))
        duration = int(round(180 + 320 * strength))
        records.append({
            "index": index,
            "x": max(0, min(width - 1, x)),
            "y": max(0, min(height - 1, y)),
            "saliency_strength": round(strength, 4),
            "simulated_duration_ms": duration,
        })

    # Overlay with numbered fixation circles and a connected, directional path.
    overlay = base.copy()
    draw = ImageDraw.Draw(overlay, "RGBA")
    font = ImageFont.load_default()
    coords = [(p["x"], p["y"]) for p in records]
    if len(coords) > 1:
        draw.line(coords, fill=(0, 108, 102, 225), width=max(3, width // 420), joint="curve")
        for (x1, y1), (x2, y2) in zip(coords, coords[1:]):
            # Small arrow head pointing toward the next fixation.
            dx, dy = x2 - x1, y2 - y1
            length = max((dx * dx + dy * dy) ** 0.5, 1.0)
            ux, uy = dx / length, dy / length
            px, py = -uy, ux
            size = max(7, width // 110)
            tipx, tipy = x2 - ux * size * 1.8, y2 - uy * size * 1.8
            draw.polygon([(tipx, tipy), (tipx - ux*size + px*size*.65, tipy - uy*size + py*size*.65),
                          (tipx - ux*size - px*size*.65, tipy - uy*size - py*size*.65)],
                         fill=(0, 108, 102, 235))
    radius = max(10, min(width, height) // 38)
    for p in records:
        x, y = p["x"], p["y"]
        draw.ellipse((x-radius-3, y-radius-3, x+radius+3, y+radius+3),
                     fill=(255, 255, 255, 220), outline=(0, 108, 102, 245), width=3)
        draw.ellipse((x-radius, y-radius, x+radius, y+radius),
                     fill=(217, 130, 69, 230), outline=(255, 255, 255, 255), width=2)
        label = str(p["index"])
        bbox = draw.textbbox((0, 0), label, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        draw.text((x - tw/2, y - th/2 - 1), label, fill=(255, 255, 255, 255), font=font)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    overlay_name = "virtual_gaze_scanpath.png"
    overlay.save(output_dir / overlay_name, format="PNG")
    metadata_name = "virtual_gaze_fixations.json"
    payload = {
        "method": "saliency-driven greedy peak selection with spatial inhibition-of-return",
        "interpretation": "simulated virtual gaze; not measured human eye-tracking data",
        "image_width": width,
        "image_height": height,
        "fixations": records,
    }
    (output_dir / metadata_name).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return {"virtual_gaze_map": overlay_name, "virtual_fixations": records,
            "virtual_gaze_method": payload["method"], "virtual_gaze_note": payload["interpretation"]}
