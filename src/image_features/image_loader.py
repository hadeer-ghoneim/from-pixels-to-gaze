"""Manifest reading and image decoding.

The existing `data/processed/image_manifest.csv` is the only source of image
paths. Images are never moved, renamed, resized or rewritten.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError

logger = logging.getLogger(__name__)

MANIFEST_COLUMNS = (
    "image_name", "representative_path", "number_of_matches", "all_matching_paths",
)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
_SAFE = re.compile(r"[^A-Za-z0-9._-]")


class ImageLoadError(RuntimeError):
    """Image missing, unreadable, corrupt or unsupported."""


class ImageSizeError(ImageLoadError):
    """Image size differs from the expected stimulus size."""


class ManifestError(ValueError):
    """The manifest is malformed or inconsistent."""


@dataclass(frozen=True)
class LoadedImage:
    """Decoded pixels as float32 in [0, 1]: (H, W) gray or (H, W, 3) RGB."""

    pixels: np.ndarray
    source_mode: str
    path: Path

    @property
    def height(self) -> int:
        return int(self.pixels.shape[0])

    @property
    def width(self) -> int:
        return int(self.pixels.shape[1])


def is_macos_metadata(path: str | Path) -> bool:
    """True for `__MACOSX` content and AppleDouble `._*` files."""
    p = Path(str(path).replace("\\", "/"))
    return "__MACOSX" in p.parts or p.name.startswith("._")


def list_image_files(directory: str | Path) -> list[Path]:
    """Sorted image files under `directory`, ignoring macOS metadata."""
    root = Path(directory)
    return sorted(
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        and not is_macos_metadata(p.relative_to(root))
    )


def image_stem(image_name: str) -> str:
    """Deterministic, filesystem-safe output stem for an image name."""
    stem = _SAFE.sub("_", Path(image_name).stem)
    if not stem:
        raise ManifestError(f"Cannot derive an output name from {image_name!r}")
    return stem


def load_manifest(
    manifest_path: str | Path, project_root: str | Path
) -> pd.DataFrame:
    """Read and validate the manifest; adds `resolved_path` (absolute Path).

    Rows are sorted by image_name for deterministic processing.
    """
    manifest_path = Path(manifest_path)
    if not manifest_path.is_file():
        raise ManifestError(f"Manifest not found: {manifest_path}")
    frame = pd.read_csv(manifest_path, dtype=str, keep_default_na=False)
    missing = [c for c in MANIFEST_COLUMNS if c not in frame.columns]
    if missing:
        raise ManifestError(f"Manifest is missing columns: {missing}")
    if frame["image_name"].duplicated().any():
        dupes = frame.loc[frame["image_name"].duplicated(), "image_name"].tolist()
        raise ManifestError(f"Duplicate image_name entries: {dupes[:5]}")
    if (frame["representative_path"].str.strip() == "").any():
        raise ManifestError("Manifest has empty representative_path entries")
    metadata = [p for p in frame["representative_path"] if is_macos_metadata(p)]
    if metadata:
        raise ManifestError(f"Manifest points to macOS metadata files: {metadata[:5]}")
    stems = frame["image_name"].map(image_stem)
    if stems.duplicated().any():
        raise ManifestError("Different image names map to the same output stem")

    root = Path(project_root)
    frame = frame.sort_values("image_name").reset_index(drop=True)
    frame["resolved_path"] = [
        root / Path(p.replace("\\", "/")) for p in frame["representative_path"]
    ]
    return frame


def check_manifest_paths(manifest: pd.DataFrame) -> pd.DataFrame:
    """Rows whose resolved path does not exist (empty frame if all exist)."""
    exists = manifest["resolved_path"].map(lambda p: Path(p).is_file())
    return manifest.loc[~exists, ["image_name", "representative_path"]]


def load_image(
    path: str | Path, expected_size: tuple[int, int] | None = None
) -> LoadedImage:
    """Decode an image without resizing or applying EXIF rotation.

    Gray images stay (H, W); 16-bit images are scaled by 65535; all other modes
    become RGB (alpha is discarded). `expected_size` is (width, height).
    """
    path = Path(path)
    if is_macos_metadata(path):
        raise ImageLoadError(f"Refusing to load macOS metadata file: {path}")
    if not path.is_file():
        raise ImageLoadError(f"Image file not found: {path}")
    try:
        with Image.open(path) as img:
            img.load()
            mode = img.mode
            if mode in ("I;16", "I;16L", "I;16B"):
                pixels = np.asarray(img).astype(np.float32) / 65535.0
            elif mode in ("L", "LA", "La", "1"):
                pixels = np.asarray(img.convert("L"), dtype=np.float32) / 255.0
            else:
                pixels = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError,
            Image.DecompressionBombError) as exc:
        raise ImageLoadError(f"Cannot decode image {path}: {exc}") from exc

    loaded = LoadedImage(pixels=pixels, source_mode=mode, path=path)
    if expected_size is not None and (loaded.width, loaded.height) != tuple(expected_size):
        raise ImageSizeError(
            f"{path.name}: size {(loaded.width, loaded.height)} != expected "
            f"{tuple(expected_size)} (images are never resized)"
        )
    return loaded
