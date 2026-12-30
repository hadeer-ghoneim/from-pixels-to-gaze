"""Canonical image geometry shared with COCO-FreeView research extraction."""
from __future__ import annotations

from pathlib import Path

from PIL import Image

RESEARCH_SIZE = (1680, 1050)
LETTERBOX_RGB = (127, 127, 127)


def prepare_research_input(image_path: Path, output_dir: Path) -> Path:
    """Aspect-preserving resize and center-letterbox to the research dimensions.

    The resulting canonical image is the feature-extraction input; the original
    upload remains stored unchanged.
    """
    image_path = Path(image_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / "canonical_research_input.png"
    target_width, target_height = RESEARCH_SIZE
    with Image.open(image_path) as source:
        image = source.convert("RGB")
        width, height = image.size
        if width <= 0 or height <= 0:
            raise ValueError("Uploaded image has invalid dimensions")
        scale = min(target_width / width, target_height / height)
        resized_size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
        resized = image.resize(resized_size, Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", RESEARCH_SIZE, LETTERBOX_RGB)
        offset = ((target_width - resized_size[0]) // 2, (target_height - resized_size[1]) // 2)
        canvas.paste(resized, offset)
        canvas.save(destination, format="PNG", optimize=True)
    return destination
