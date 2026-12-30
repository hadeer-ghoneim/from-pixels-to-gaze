"""Manifest-driven, resumable feature extraction.

Uses only the image manifest (no gaze data). Per image and family one `.npz`
file is written atomically, so interrupted runs leave no corrupt outputs, and
valid files made with identical parameters are skipped on re-runs. Failures are
logged, recorded in `metadata/errors.csv` and returned, never silently skipped.

Families
--------
Computed from the image: luminance, local_contrast, gabor, fft, gradients,
center_surround, local_fft.
Derived: orientation_contrast is computed from the *stored* Gabor energy (never
from the image). It is recomputed whenever its own parameters or the Gabor
parameters change; the image is only loaded if some image-based family is missing.

Output layout (under `outputs/image_features/` by default)::

    <family>/<stem>.npz                                 one file per image and family
    combined_features/global_descriptors.csv            one row per image
    metadata/extraction_config.json, feature_index.csv, errors.csv
    diagnostics/, visualizations/                       written by notebooks
"""
from __future__ import annotations

import json
import logging
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .contrast_features import extract_center_surround_features, extract_contrast_features
from .color_features import extract_color_features
from .feature_config import FAMILIES, FAMILY_DEPENDENCIES, FeatureConfig
from .feature_maps import (
    FAMILY_ARRAYS, NAN_ALLOWED_FAMILIES, DependencyError, FeatureStore, family_path,
    output_is_current, read_scalars, write_family_file,
)
from .fft_features import BAND_NAMES, extract_fft_features, local_fft_features
from .gabor_features import GaborBank, extract_gabor_features
from .gradient_features import extract_gradient_features
from .image_loader import ManifestError, check_manifest_paths, load_manifest
from .image_preprocessing import PreparedImage, block_grid, prepare_image, prepare_luminance
from .luminance_features import extract_luminance_features
from .orientation_contrast import extract_orientation_contrast_features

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


def canonical_families(families: tuple[str, ...] | list[str] | None) -> tuple[str, ...]:
    """Validate and order families so dependencies are processed first."""
    requested = tuple(families) if families else FAMILIES
    unknown = [f for f in requested if f not in FAMILY_ARRAYS]
    if unknown:
        raise ValueError(f"Unknown families: {unknown}")
    return tuple(f for f in FAMILIES if f in requested)


def extract_family(
    family: str, lum: np.ndarray, config: FeatureConfig, bank: GaborBank | None = None,
    rgb: np.ndarray | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Compute one image-based family's (maps, scalars) from a luminance image."""
    boundary = config.preprocessing.boundary
    if family == "color":
        if rgb is None:
            raise ValueError("Original RGB pixels are required for color features")
        return extract_color_features(rgb, config.color, boundary)
    if family == "luminance":
        return extract_luminance_features(lum, config.luminance, boundary)
    if family == "local_contrast":
        return extract_contrast_features(lum, config.contrast, boundary)
    if family == "gradients":
        return extract_gradient_features(lum, config.gradients, boundary)
    if family == "fft":
        return {}, extract_fft_features(lum, config.fft)
    if family == "center_surround":
        return extract_center_surround_features(lum, config.center_surround, boundary)
    if family == "local_fft":
        return local_fft_features(lum, config.local_fft, boundary)
    if family == "gabor":
        if bank is None:
            raise ValueError("A GaborBank is required for the gabor family")
        return extract_gabor_features(lum, bank, config.gabor.stride)
    if family in FAMILY_DEPENDENCIES:
        raise ValueError(f"{family!r} is derived; use extract_derived_family")
    raise ValueError(f"Unknown family {family!r}")


def extract_derived_family(
    family: str, energy: np.ndarray, thetas_deg: np.ndarray, config: FeatureConfig
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Compute a derived family from stored Gabor energy (n_o, n_f, H', W')."""
    if family != "orientation_contrast":
        raise ValueError(f"{family!r} is not a derived family")
    return extract_orientation_contrast_features(
        energy, thetas_deg, config.gabor.stride, config.orientation_contrast,
        config.preprocessing.boundary)


def _check_values(family: str, maps: dict[str, np.ndarray]) -> None:
    for key, value in maps.items():
        if family in NAN_ALLOWED_FAMILIES:
            bad = bool(np.isinf(value).any())  # NaN marks invalid locations or bands
        else:
            bad = not np.isfinite(value).all()
        if bad:
            raise FloatingPointError(f"Invalid values in {family}/{key}")


def _stored(array: np.ndarray, config: FeatureConfig) -> np.ndarray:
    """Round-trip through the storage dtype so derived values never depend on the code path."""
    return np.asarray(array).astype(config.storage.dtype).astype(np.float32)


def _gabor_source(
    output_dir: Path, image_name: str, config: FeatureConfig,
    produced: dict[str, object] | None,
) -> dict[str, object]:
    """Gabor energy, orientations and size for deriving orientation contrast."""
    if produced is not None:
        return produced
    path = family_path(output_dir, "gabor", image_name)
    ok, reason = output_is_current(path, "gabor", config)
    if not ok:
        raise DependencyError(
            f"orientation_contrast needs current gabor features for {image_name} ({reason}); "
            "include 'gabor' in the families to extract")
    maps, scalars = FeatureStore(output_dir).load_family(image_name, "gabor")
    energy = maps["gabor_energy"]
    return {"energy": energy.data.astype(np.float32), "thetas": scalars["orientations_deg"],
            "width": energy.image_width, "height": energy.image_height}


def process_image(
    image_name: str,
    image_path: Path,
    output_dir: Path,
    config: FeatureConfig,
    families: tuple[str, ...],
    bank: GaborBank | None,
    force: bool = False,
) -> ImageResult:
    """Extract all missing or stale families for one image.

    The image is loaded lazily: only when an image-based family must be computed.
    """
    families = canonical_families(families)
    todo: list[str] = []
    cached: list[str] = []
    for family in families:
        path = family_path(output_dir, family, image_name)
        current = (False, "forced") if force else output_is_current(path, family, config)
        (cached if current[0] else todo).append(family)
    if not todo:
        return ImageResult(image_name, "cached", cached=cached)

    try:
        prepared: PreparedImage | None = None
        produced: dict[str, object] | None = None
        for family in todo:
            if family in FAMILY_DEPENDENCIES:
                source = _gabor_source(output_dir, image_name, config, produced)
                maps, scalars = extract_derived_family(
                    family, source["energy"], source["thetas"], config)  # type: ignore[arg-type]
                width, height = int(source["width"]), int(source["height"])  # type: ignore[arg-type]
            else:
                if prepared is None:
                    prepared = prepare_image(
                        image_path, config.preprocessing, keep_rgb=("color" in todo)
                    )
                maps, scalars = extract_family(
                    family, prepared.luminance, config, bank, rgb=prepared.rgb
                )
                width, height = prepared.width, prepared.height
            _check_values(family, maps)
            write_family_file(
                family_path(output_dir, family, image_name), family, maps, scalars,
                config=config, image_width=width, image_height=height,
            )
            if family == "gabor":
                produced = {
                    "energy": _stored(maps["gabor_energy"], config),
                    "thetas": scalars["orientations_deg"], "width": width, "height": height,
                }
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
        color = scalars("color")
        row["color_global_mean_rg"] = float(color["global_mean_rg"]) if color else np.nan
        row["color_global_std_rg"] = float(color["global_std_rg"]) if color else np.nan
        row["color_global_mean_by"] = float(color["global_mean_by"]) if color else np.nan
        row["color_global_std_by"] = float(color["global_std_by"]) if color else np.nan
        row["color_global_mean_chroma"] = float(color["global_mean_chroma"]) if color else np.nan
        row["color_achromatic_fraction"] = float(color["achromatic_fraction"]) if color else np.nan
        for i, sigma in enumerate(config.color.contrast_sigmas):
            row[f"color_local_contrast_sigma{sigma:g}"] = (
                float(color["global_mean_color_contrast"][i]) if color else np.nan
            )

        cs = scalars("center_surround")
        for i, (sc, ss) in enumerate(config.center_surround.scales_px):
            row[f"mean_dog_abs_{sc:g}_{ss:g}"] = (
                float(cs["global_mean_dog_abs"][i]) if cs else np.nan)
        oc = scalars("orientation_contrast")
        for i, (sc, ss) in enumerate(config.orientation_contrast.scales_px):
            row[f"mean_oc_l1_{sc:g}_{ss:g}"] = float(oc["global_mean_l1"][i]) if oc else np.nan
            row[f"oc_valid_fraction_{sc:g}_{ss:g}"] = (
                float(oc["valid_fraction"][i]) if oc else np.nan)
        lf = scalars("local_fft")
        for k, ws in enumerate(config.local_fft.window_sizes):
            for b, band in enumerate(BAND_NAMES):
                row[f"local_fft_{ws}px_{band}_mean_rms"] = (
                    float(lf["global_mean_band_rms"][k, b]) if lf else np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------- costs
def _n_maps(config: FeatureConfig) -> dict[str, int]:
    oc = config.orientation_contrast
    n_f = len(config.gabor.wavelengths_px)
    per_scale = (2 * (1 + n_f) if oc.per_wavelength else 2) + 3
    return {
        "luminance": 1 + len(config.luminance.local_sigmas),
        "local_contrast": len(config.contrast.sigmas),
        "gradients": 3,
        "gabor": config.gabor.n_orientations * n_f,
        "orientation_contrast": per_scale * len(oc.scales_px),
        "center_surround": 4 * len(config.center_surround.scales_px),
        "local_fft": len(config.local_fft.window_sizes) * 5,
        "color": 3 + 3 * len(config.color.contrast_sigmas),
    }


def estimate_storage(
    config: FeatureConfig, n_images: int = 4317, width: int = 1680, height: int = 1050
) -> pd.DataFrame:
    """Uncompressed map bytes per family (before .npz compression)."""
    itemsize = np.dtype(config.storage.dtype).itemsize

    def cells(stride: int) -> int:
        return block_grid(height, stride)[0].size * block_grid(width, stride)[0].size

    rows = []
    for family, n_maps in _n_maps(config).items():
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


def synthetic_benchmark_image(width: int, height: int, seed: int) -> np.ndarray:
    """Luminance with a roughly 1/f spectrum and one inverted block (benchmarks only)."""
    rng = np.random.default_rng(seed)
    fy = np.fft.fftfreq(height)[:, None]
    fx = np.fft.fftfreq(width)[None, :]
    radius = np.maximum(np.hypot(fy, fx), 1.0 / max(height, width))
    img = np.fft.ifft2(np.fft.fft2(rng.normal(size=(height, width))) / radius).real
    img = (img - img.min()) / (img.max() - img.min())
    block = (slice(height // 3, height // 2), slice(width // 4, width // 3))
    img[block] = 1.0 - img[block]
    return img.astype(np.float32)


def benchmark_extraction(
    config: FeatureConfig | None = None,
    image_paths: list[str | Path] | None = None,
    n_synthetic: int = 2,
    families: tuple[str, ...] | None = None,
) -> pd.DataFrame:
    """Time every family and measure its real compressed file size on a few images.

    Uses the given real images, or `n_synthetic` in-memory synthetic images of the
    configured stimulus size. Output goes to a temporary directory that is deleted.
    Returns seconds and megabytes per image for each family plus a total row.
    """
    config = config or FeatureConfig()
    families = canonical_families(families)
    if any(f in FAMILY_DEPENDENCIES for f in families) and "gabor" not in families:
        raise ValueError("Benchmarking orientation_contrast requires 'gabor' in families")
    width, height = config.preprocessing.expected_size or (1680, 1050)
    if image_paths:
        prepared_images = [prepare_image(p, config.preprocessing, keep_rgb=("color" in families))
                           for p in image_paths]
        luminances = [item.luminance for item in prepared_images]
        rgb_images = [item.rgb for item in prepared_images]
    else:
        luminances = [synthetic_benchmark_image(width, height, seed) for seed in range(n_synthetic)]
        # Distinct synthetic channels exercise the color path without implying calibrated stimuli.
        rgb_images = [np.stack((lum, np.roll(lum, 1, axis=0), np.roll(lum, 1, axis=1)), axis=-1)
                      for lum in luminances]
    bank = GaborBank(config.gabor, config.preprocessing.boundary) if "gabor" in families else None
    seconds: dict[str, list[float]] = {f: [] for f in families}
    megabytes: dict[str, list[float]] = {f: [] for f in families}
    with tempfile.TemporaryDirectory() as tmp:
        for i, lum in enumerate(luminances):
            h, w = lum.shape
            rgb = rgb_images[i]
            stored: tuple[np.ndarray, np.ndarray] | None = None
            for family in families:
                start = time.perf_counter()
                if family in FAMILY_DEPENDENCIES:
                    maps, scalars = extract_derived_family(family, stored[0], stored[1], config)
                else:
                    maps, scalars = extract_family(family, lum, config, bank, rgb=rgb)
                seconds[family].append(time.perf_counter() - start)
                if family == "gabor":
                    stored = (_stored(maps["gabor_energy"], config), scalars["orientations_deg"])
                path = Path(tmp) / family / f"bench{i}.npz"
                write_family_file(path, family, maps, scalars, config=config,
                                  image_width=w, image_height=h)
                megabytes[family].append(path.stat().st_size / 1e6)
    frame = pd.DataFrame([
        {"family": f, "seconds_per_image": float(np.mean(seconds[f])),
         "mb_per_image": float(np.mean(megabytes[f]))} for f in families])
    total = {"family": "total", "seconds_per_image": frame["seconds_per_image"].sum(),
             "mb_per_image": frame["mb_per_image"].sum()}
    return pd.concat([frame, pd.DataFrame([total])], ignore_index=True)


def estimate_costs(
    config: FeatureConfig, n_images: int = 4317, benchmark: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Storage (uncompressed estimate) and, if a benchmark is given, measured
    runtime and compressed size extrapolated to `n_images`.

    Runtime depends on the machine, so it is only reported from a benchmark run
    (see `benchmark_extraction`). Expect roughly 1-1.5 GB peak memory per image
    (full-resolution Gabor and center-surround intermediates).
    """
    table = estimate_storage(config, n_images).rename(
        columns={"mb_per_image": "raw_mb_per_image", "gb_total": "raw_gb_total"})
    if benchmark is not None:
        measured = benchmark.rename(columns={"mb_per_image": "measured_mb_per_image"})
        table = table.merge(measured, on="family", how="outer")
        table["measured_gb_total"] = table["measured_mb_per_image"] * n_images / 1e3
        table["hours_total"] = table["seconds_per_image"] * n_images / 3600.0
    return table


# ----------------------------------------------------------------------- run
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
    families = canonical_families(families)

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
        logger.warning("%d manifest image path(s) do not exist; they are reported as "
                       "failures if an image-based family needs them", len(missing))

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
