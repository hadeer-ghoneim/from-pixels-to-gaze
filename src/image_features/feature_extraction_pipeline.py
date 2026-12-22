"""Manifest-driven, resumable feature extraction.

Uses only the image manifest (no gaze data). Per image and family one `.npz`
file is written atomically, so interrupted runs leave no corrupt outputs, and
valid files made with identical parameters are skipped on re-runs. Failures are
logged, recorded in `metadata/errors.csv` and returned, never silently skipped.

Output layout (under `outputs/image_features/` by default)::

    luminance/ local_contrast/ gabor/ gradients/ fft/   <stem>.npz per image
    combined_features/global_descriptors.csv            one row per image
    metadata/extraction_config.json, feature_index.csv, errors.csv
    visualizations/                                     written by notebooks
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .contrast_features import extract_contrast_features
from .feature_config import FAMILIES, FeatureConfig
from .feature_maps import (
    FAMILY_ARRAYS, family_path, output_is_current, read_scalars, write_family_file,
)
from .fft_features import BAND_NAMES, extract_fft_features
from .gabor_features import GaborBank, extract_gabor_features
from .gradient_features import extract_gradient_features
from .image_loader import ManifestError, check_manifest_paths, load_manifest
from .image_preprocessing import PreparedImage, block_grid, prepare_luminance
from .luminance_features import extract_luminance_features

logger = logging.getLogger(__name__)

DEFAULT_MANIFEST = Path("data/processed/image_manifest.csv")
DEFAULT_OUTPUT = Path("outputs/image_features")


@dataclass
class ImageResult:
    image_name: str
    status: str  # "computed" | "cached" | "failed"
    computed: list[str] = field(default_factory=list)
    cached: list[str] = field(default_factory=list)
    error_type: str = ""
    error_message: str = ""


@dataclass
class ExtractionSummary:
    output_dir: Path
    results: list[ImageResult]

    def count(self, status: str) -> int:
        return sum(r.status == status for r in self.results)

    @property
    def n_images(self) -> int:
        return len(self.results)

    def failures(self) -> pd.DataFrame:
        rows = [
            {"image_name": r.image_name, "error_type": r.error_type,
             "error_message": r.error_message}
            for r in self.results if r.status == "failed"
        ]
        return pd.DataFrame(rows, columns=["image_name", "error_type", "error_message"])

    def as_frame(self) -> pd.DataFrame:
        return pd.DataFrame([{
            "image_name": r.image_name, "status": r.status,
            "computed": ",".join(r.computed), "cached": ",".join(r.cached),
        } for r in self.results])


def extract_family(
    family: str, lum: np.ndarray, config: FeatureConfig, bank: GaborBank | None = None
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Compute one family's (maps, scalars) from a luminance image."""
    boundary = config.preprocessing.boundary
    if family == "luminance":
        return extract_luminance_features(lum, config.luminance, boundary)
    if family == "local_contrast":
        return extract_contrast_features(lum, config.contrast, boundary)
    if family == "gradients":
        return extract_gradient_features(lum, config.gradients, boundary)
    if family == "fft":
        return {}, extract_fft_features(lum, config.fft)
    if family == "gabor":
        if bank is None:
            raise ValueError("A GaborBank is required for the gabor family")
        return extract_gabor_features(lum, bank, config.gabor.stride)
    raise ValueError(f"Unknown family {family!r}")


def _assert_finite(family: str, maps: dict[str, np.ndarray]) -> None:
    for key, value in maps.items():
        if not np.isfinite(value).all():
            raise FloatingPointError(f"Non-finite values in {family}/{key}")


def process_image(
    image_name: str,
    image_path: Path,
    output_dir: Path,
    config: FeatureConfig,
    families: tuple[str, ...],
    bank: GaborBank | None,
    force: bool = False,
) -> ImageResult:
    """Extract all missing or stale families for one image."""
    todo: list[str] = []
    cached: list[str] = []
    for family in families:
        path = family_path(output_dir, family, image_name)
        current = (False, "forced") if force else output_is_current(path, family, config)
        (cached if current[0] else todo).append(family)
    if not todo:
        return ImageResult(image_name, "cached", cached=cached)

    try:
        prepared: PreparedImage = prepare_luminance(image_path, config.preprocessing)
        for family in todo:
            maps, scalars = extract_family(family, prepared.luminance, config, bank)
            _assert_finite(family, maps)
            write_family_file(
                family_path(output_dir, family, image_name), family, maps, scalars,
                config=config, image_width=prepared.width, image_height=prepared.height,
            )
    except Exception as exc:  # recorded and reported, never swallowed
        logger.error("Failed to process %s: %s: %s", image_name, type(exc).__name__, exc)
        return ImageResult(
            image_name, "failed", cached=cached,
            error_type=type(exc).__name__, error_message=str(exc),
        )
    return ImageResult(image_name, "computed", computed=todo, cached=cached)


def build_feature_index(
    names: list[str], output_dir: Path, config: FeatureConfig, families: tuple[str, ...]
) -> pd.DataFrame:
    """One row per image with the validity of each family's file."""
    rows = []
    for name in names:
        row: dict[str, object] = {"image_name": name}
        for family in families:
            path = family_path(output_dir, family, name)
            ok, reason = output_is_current(path, family, config)
            row[f"{family}_valid"] = ok
            row[f"{family}_file"] = str(path.relative_to(output_dir)) if ok else ""
            row[f"{family}_status"] = reason
        rows.append(row)
    return pd.DataFrame(rows)


def build_global_descriptor_table(
    names: list[str], output_dir: Path, config: FeatureConfig
) -> pd.DataFrame:
    """Per-image scalar descriptors read from valid files (NaN where unavailable)."""
    rows = []
    for name in names:
        row: dict[str, object] = {"image_name": name}

        def scalars(family: str) -> dict[str, np.ndarray] | None:
            path = family_path(output_dir, family, name)
            if output_is_current(path, family, config)[0]:
                return read_scalars(path, family)
            return None

        lum = scalars("luminance")
        row["mean_luminance"] = float(lum["global_mean"]) if lum else np.nan
        row["std_luminance"] = float(lum["global_std"]) if lum else np.nan
        con = scalars("local_contrast")
        for i, sigma in enumerate(config.contrast.sigmas):
            row[f"mean_local_contrast_sigma{sigma:g}"] = (
                float(con["global_mean_contrast"][i]) if con else np.nan
            )
        grad = scalars("gradients")
        row["mean_gradient_magnitude"] = (
            float(grad["global_mean_magnitude"]) if grad else np.nan
        )
        gab = scalars("gabor")
        row["mean_gabor_energy"] = float(gab["global_mean_energy"].mean()) if gab else np.nan
        fft = scalars("fft")
        for i, band in enumerate(BAND_NAMES):
            row[f"fft_{band}_power_fraction"] = (
                float(fft["band_power_fraction"][i]) if fft else np.nan
            )
        row["fft_total_power"] = float(fft["total_power"]) if fft else np.nan
        row["fft_spectral_slope"] = float(fft["spectral_slope"]) if fft else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def estimate_storage(
    config: FeatureConfig, n_images: int = 4317, width: int = 1680, height: int = 1050
) -> pd.DataFrame:
    """Uncompressed map bytes per family (before .npz compression)."""
    itemsize = np.dtype(config.storage.dtype).itemsize

    def cells(stride: int) -> int:
        return block_grid(height, stride)[0].size * block_grid(width, stride)[0].size

    channels = {
        "luminance": 1 + len(config.luminance.local_sigmas),
        "local_contrast": len(config.contrast.sigmas),
        "gradients": 3,
        "gabor": config.gabor.n_orientations * len(config.gabor.wavelengths_px),
    }
    rows = []
    for family, n_maps in channels.items():
        per_image = n_maps * cells(config.stride_for(family)) * itemsize
        rows.append({
            "family": family, "maps_per_image": n_maps, "stride": config.stride_for(family),
            "mb_per_image": per_image / 1e6, "gb_total": per_image * n_images / 1e9,
        })
    frame = pd.DataFrame(rows)
    total = {"family": "total", "maps_per_image": frame["maps_per_image"].sum(),
             "stride": "", "mb_per_image": frame["mb_per_image"].sum(),
             "gb_total": frame["gb_total"].sum()}
    return pd.concat([frame, pd.DataFrame([total])], ignore_index=True)


def run_extraction(
    project_root: str | Path,
    config: FeatureConfig | None = None,
    manifest_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    image_names: list[str] | None = None,
    max_images: int | None = None,
    families: tuple[str, ...] | None = None,
    force: bool = False,
    cache_kernel_ffts: bool = True,
    progress_every: int = 50,
) -> ExtractionSummary:
    """Extract features for the manifest images (or a deterministic subset).

    Images are processed in sorted name order; `max_images` takes the first N.
    Paths are resolved against `project_root`; relative `manifest_path` and
    `output_dir` are also taken relative to it.
    """
    config = config or FeatureConfig()
    root = Path(project_root)
    manifest_path = root / (manifest_path or DEFAULT_MANIFEST)
    output_dir = root / (output_dir or DEFAULT_OUTPUT)
    families = tuple(families or FAMILIES)
    unknown = [f for f in families if f not in FAMILY_ARRAYS]
    if unknown:
        raise ValueError(f"Unknown families: {unknown}")

    manifest = load_manifest(manifest_path, root)
    if image_names is not None:
        absent = sorted(set(image_names) - set(manifest["image_name"]))
        if absent:
            raise ManifestError(f"Images not in manifest: {absent[:5]}")
        manifest = manifest[manifest["image_name"].isin(image_names)]
    if max_images is not None:
        manifest = manifest.head(max_images)
    manifest = manifest.reset_index(drop=True)

    missing = check_manifest_paths(manifest)
    if len(missing):
        logger.warning("%d manifest image path(s) do not exist; they will be reported "
                       "as failures", len(missing))

    (output_dir / "metadata").mkdir(parents=True, exist_ok=True)
    with open(output_dir / "metadata" / "extraction_config.json", "w", encoding="utf-8") as fh:
        json.dump({**config.to_dict(), "families": families}, fh, indent=2)

    bank = (
        GaborBank(config.gabor, config.preprocessing.boundary, cache_kernel_ffts)
        if "gabor" in families else None
    )
    results: list[ImageResult] = []
    total = len(manifest)
    for i, row in enumerate(manifest.itertuples(index=False), start=1):
        results.append(process_image(
            row.image_name, Path(row.resolved_path), output_dir, config, families, bank, force
        ))
        if progress_every and (i % progress_every == 0 or i == total):
            logger.info("Processed %d/%d images", i, total)

    summary = ExtractionSummary(output_dir=output_dir, results=results)
    names = manifest["image_name"].tolist()
    build_feature_index(names, output_dir, config, families).to_csv(
        output_dir / "metadata" / "feature_index.csv", index=False)
    summary.failures().to_csv(output_dir / "metadata" / "errors.csv", index=False)
    (output_dir / "combined_features").mkdir(exist_ok=True)
    build_global_descriptor_table(names, output_dir, config).to_csv(
        output_dir / "combined_features" / "global_descriptors.csv", index=False)
    logger.info(
        "Done: %d computed, %d cached, %d failed",
        summary.count("computed"), summary.count("cached"), summary.count("failed"),
    )
    return summary
