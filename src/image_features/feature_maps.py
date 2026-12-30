"""Feature map access API, coordinate sampling and on-disk format.

Coordinate convention (identical to the fixation data, no conversion needed)
----------------------------------------------------------------------------
(x, y) are continuous image coordinates in pixels: x to the right, y downward,
origin at the top-left corner of the image, valid range 0 <= x <= width and
0 <= y <= height. Pixel (row r, col c) covers [c, c+1) x [r, r+1); its center
is (c + 0.5, r + 0.5). Arrays are indexed [..., row, col] = [..., y, x].

Storage grid
------------
Maps may be stored block-averaged by `stride`. Cell (i, j) covers rows
[i*stride, min((i+1)*stride, H)) and the analogous columns; its value sits at
the cell center. The image width and height are always stored, so every map
can be queried in full-image coordinates.

Sampling
--------
* bilinear (default): interpolation between cell centers. Within the outer
  half-cell at the border the edge value is held constant (no extrapolation).
* nearest: value of the cell containing (x, y).
* Coordinates outside [0, W] x [0, H] or non-finite are NEVER clipped: they
  return NaN (out_of_bounds="nan") or raise (out_of_bounds="raise").
"""
from __future__ import annotations

import os
import zipfile
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .feature_config import FAMILIES, SCHEMA_VERSION, FeatureConfig
from .image_loader import image_stem
from .image_preprocessing import block_grid

FAMILY_ARRAYS: dict[str, dict[str, tuple[str, ...]]] = {
    "luminance": {
        "maps": ("luminance", "local_mean_luminance"),
        "scalars": ("global_mean", "global_std", "sigmas"),
    },
    "local_contrast": {
        "maps": ("local_contrast",),
        "scalars": ("global_mean_contrast", "sigmas"),
    },
    "gradients": {
        "maps": ("grad_x", "grad_y", "grad_magnitude"),
        "scalars": ("global_mean_magnitude",),
    },
    "gabor": {
        "maps": ("gabor_energy",),
        "scalars": ("global_mean_energy", "wavelengths_px", "orientations_deg", "sigmas_px"),
    },
    "fft": {
        "maps": (),
        "scalars": (
            "radial_freq", "radial_power", "radial_counts", "band_edges",
            "band_power", "band_power_fraction", "total_power", "spectral_slope",
        ),
    },
}
FAMILY_ARRAYS["color"] = {
    "maps": ("color_rg", "color_by", "color_chroma", "color_contrast_rg",
             "color_contrast_by", "color_contrast"),
    "scalars": ("global_mean_rg", "global_std_rg", "global_mean_by", "global_std_by",
                "global_mean_chroma", "global_mean_color_contrast", "achromatic_fraction",
                "sigmas", "is_gray", "space"),
}
FAMILY_ARRAYS["orientation_contrast"] = {
    "maps": ("oc_l1", "oc_angle_diff_deg", "oc_coherence_center", "oc_coherence_surround",
             "oc_energy_contrast"),
    "scalars": ("scales_px", "per_wavelength", "global_mean_l1", "valid_fraction"),
}
FAMILY_ARRAYS["center_surround"] = {
    "maps": ("dog_signed", "dog_abs", "cs_contrast_center", "cs_contrast_surround"),
    "scalars": ("scales_px", "global_mean_dog_abs"),
}
FAMILY_ARRAYS["local_fft"] = {
    "maps": ("local_fft_band_rms", "local_fft_total_rms", "local_fft_inside_fraction"),
    "scalars": ("window_sizes", "hop_px", "band_edges", "band_bin_counts", "band_valid",
                "global_mean_band_rms"),
}
# Families whose maps legitimately contain NaN (invalid locations or bands, never zeros).
NAN_ALLOWED_FAMILIES = frozenset({"orientation_contrast", "local_fft"})
LOG_RATIO_EPS = 1e-4  # luminance units, for cs_contrast_log_ratio
META_KEYS = ("schema_version", "family", "config_hash", "image_height", "image_width", "stride")
DERIVED_GABOR = ("gabor_orientation_energy", "gabor_frequency_energy", "gabor_aggregate_energy")
DERIVED_CS = ("cs_contrast_diff", "cs_contrast_log_ratio")
DERIVED_LOCAL_FFT = ("local_fft_band_fraction",)
MAP_TO_FAMILY = {
    **{m: fam for fam, spec in FAMILY_ARRAYS.items() for m in spec["maps"]},
    **{m: "gabor" for m in DERIVED_GABOR},
    **{m: "center_surround" for m in DERIVED_CS},
    **{m: "local_fft" for m in DERIVED_LOCAL_FFT},
    "grad_orientation": "gradients",
}
_READ_ERRORS = (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile, zlib.error)


class StaleFeatureError(RuntimeError):
    """A stored file was produced with different parameters than requested."""


class DependencyError(RuntimeError):
    """A derived family cannot be computed because a source family is missing or stale."""


def _axis_interp(coords: np.ndarray, centers: np.ndarray):
    n = centers.size
    if n == 1:
        zero = np.zeros(coords.shape, dtype=np.intp)
        return zero, zero, np.zeros(coords.shape)
    i0 = np.clip(np.searchsorted(centers, coords, side="right") - 1, 0, n - 2)
    t = np.clip((coords - centers[i0]) / (centers[i0 + 1] - centers[i0]), 0.0, 1.0)
    return i0, i0 + 1, t


@dataclass(frozen=True)
class FeatureMap:
    """A feature array with spatial axes last: (..., H', W')."""

    name: str
    data: np.ndarray
    image_width: int
    image_height: int
    stride: int

    def __post_init__(self) -> None:
        rows = block_grid(self.image_height, self.stride)[0].size
        cols = block_grid(self.image_width, self.stride)[0].size
        if self.data.ndim < 2 or self.data.shape[-2:] != (rows, cols):
            raise ValueError(
                f"Map '{self.name}' has spatial shape {self.data.shape[-2:]}, expected "
                f"{(rows, cols)} for image {self.image_width}x{self.image_height}, "
                f"stride {self.stride}"
            )

    def cell_centers(self) -> tuple[np.ndarray, np.ndarray]:
        """(row_centers, col_centers) in image coordinates."""
        r0, r1 = block_grid(self.image_height, self.stride)
        c0, c1 = block_grid(self.image_width, self.stride)
        return (r0 + r1) / 2.0, (c0 + c1) / 2.0

    def sample(
        self, x: Any, y: Any, method: str = "bilinear", out_of_bounds: str = "nan"
    ) -> np.ndarray:
        """Values at image coordinates (x, y); output shape is data.shape[:-2] + x.shape."""
        if method not in ("bilinear", "nearest"):
            raise ValueError("method must be 'bilinear' or 'nearest'")
        if out_of_bounds not in ("nan", "raise"):
            raise ValueError("out_of_bounds must be 'nan' or 'raise'")
        xa, ya = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        shape = xa.shape
        xf, yf = xa.ravel(), ya.ravel()
        inside = (
            np.isfinite(xf) & np.isfinite(yf)
            & (xf >= 0) & (xf <= self.image_width) & (yf >= 0) & (yf <= self.image_height)
        )
        if out_of_bounds == "raise" and not inside.all():
            raise ValueError(
                f"{int((~inside).sum())} coordinate(s) outside the image "
                f"[0, {self.image_width}] x [0, {self.image_height}] or non-finite"
            )
        lead = self.data.shape[:-2]
        out = np.full(lead + (xf.size,), np.nan)
        if inside.any():
            xs, ys = xf[inside], yf[inside]
            d = self.data
            if method == "nearest":
                ix = np.clip((xs // self.stride).astype(np.intp), 0, d.shape[-1] - 1)
                iy = np.clip((ys // self.stride).astype(np.intp), 0, d.shape[-2] - 1)
                values = d[..., iy, ix].astype(np.float64)
            else:
                rc, cc = self.cell_centers()
                iy0, iy1, ty = _axis_interp(ys, rc)
                ix0, ix1, tx = _axis_interp(xs, cc)
                values = 0.0
                for iy, wy in ((iy0, 1 - ty), (iy1, ty)):
                    for ix, wx in ((ix0, 1 - tx), (ix1, tx)):
                        weight = wy * wx
                        corner = d[..., iy, ix].astype(np.float64)
                        # zero-weight corners never contribute, even if NaN
                        values = values + np.where(weight > 0, weight * corner, 0.0)
            out[..., inside] = values
        return out.reshape(lead + shape)

    def to_full_resolution(self) -> np.ndarray:
        """Bilinear upsampling to (..., H, W) float32. Large for stacked maps."""
        rc, cc = self.cell_centers()
        iy0, iy1, ty = _axis_interp(np.arange(self.image_height) + 0.5, rc)
        ix0, ix1, tx = _axis_interp(np.arange(self.image_width) + 0.5, cc)
        d = self.data.astype(np.float32)
        ty = ty[:, None].astype(np.float32)
        tx = tx[None, :].astype(np.float32)

        def gather(iy: np.ndarray, ix: np.ndarray) -> np.ndarray:
            return d[..., iy[:, None], ix[None, :]]

        top = gather(iy0, ix0) * (1 - tx) + gather(iy0, ix1) * tx
        bottom = gather(iy1, ix0) * (1 - tx) + gather(iy1, ix1) * tx
        return top * (1 - ty) + bottom * ty


def derive_gabor_maps(energy: FeatureMap) -> dict[str, FeatureMap]:
    """Orientation-, frequency-specific and aggregate maps from the stored stack."""
    data = energy.data.astype(np.float32)
    kwargs = dict(
        image_width=energy.image_width, image_height=energy.image_height, stride=energy.stride
    )
    return {
        "gabor_orientation_energy": FeatureMap(
            "gabor_orientation_energy", data.mean(axis=1), **kwargs),
        "gabor_frequency_energy": FeatureMap(
            "gabor_frequency_energy", data.mean(axis=0), **kwargs),
        "gabor_aggregate_energy": FeatureMap(
            "gabor_aggregate_energy", data.mean(axis=(0, 1)), **kwargs),
    }


def derive_maps(family: str, maps: dict[str, FeatureMap]) -> dict[str, FeatureMap]:
    """Maps derived on load from a family's stored maps (nothing extra is stored).

    gabor: orientation-, frequency-specific and aggregate energy.
    center_surround: center-minus-surround contrast (linear, so exact after block
        averaging) and log((center + eps) / (surround + eps)) of the block-averaged contrasts.
    local_fft: band power fraction rms_band^2 / rms_total^2 (NaN for invalid bands
        or windows without power).
    """
    if family == "gabor":
        return derive_gabor_maps(maps["gabor_energy"])
    if family == "center_surround":
        center, surround = maps["cs_contrast_center"], maps["cs_contrast_surround"]
        c, s_ = center.data.astype(np.float32), surround.data.astype(np.float32)
        kwargs = dict(image_width=center.image_width, image_height=center.image_height,
                      stride=center.stride)
        return {
            "cs_contrast_diff": FeatureMap("cs_contrast_diff", c - s_, **kwargs),
            "cs_contrast_log_ratio": FeatureMap(
                "cs_contrast_log_ratio", np.log((c + LOG_RATIO_EPS) / (s_ + LOG_RATIO_EPS)), **kwargs),
        }
    if family == "local_fft":
        band, total = maps["local_fft_band_rms"], maps["local_fft_total_rms"]
        b, t = band.data.astype(np.float64), total.data.astype(np.float64)[:, None]
        fraction = np.full(b.shape, np.nan)
        np.divide(b ** 2, t ** 2, out=fraction, where=(t > 0) & np.isfinite(b))
        return {"local_fft_band_fraction": FeatureMap(
            "local_fft_band_fraction", fraction.astype(np.float32),
            band.image_width, band.image_height, band.stride)}
    return {}


# ----------------------------------------------------------------------------
# File IO
# ----------------------------------------------------------------------------
def family_dir(output_dir: str | Path, family: str) -> Path:
    if family not in FAMILIES:
        raise ValueError(f"Unknown family {family!r}")
    return Path(output_dir) / family


def family_path(output_dir: str | Path, family: str, image_name: str) -> Path:
    """Deterministic file path of a family's output for an image."""
    return family_dir(output_dir, family) / f"{image_stem(image_name)}.npz"


def write_family_file(
    path: Path,
    family: str,
    maps: dict[str, np.ndarray],
    scalars: dict[str, np.ndarray],
    *,
    config: FeatureConfig,
    image_width: int,
    image_height: int,
) -> None:
    """Atomically write one family file (temp file, then rename)."""
    payload: dict[str, np.ndarray] = {
        "schema_version": np.asarray(SCHEMA_VERSION),
        "family": np.asarray(family),
        "config_hash": np.asarray(config.family_hash(family)),
        "image_height": np.asarray(image_height),
        "image_width": np.asarray(image_width),
        "stride": np.asarray(config.stride_for(family)),
    }
    for key, value in maps.items():
        payload[key] = np.asarray(value).astype(config.storage.dtype)
    for key, value in scalars.items():
        payload[key] = np.asarray(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    saver = np.savez_compressed if config.storage.compress else np.savez
    with open(tmp, "wb") as handle:
        saver(handle, **payload)
    os.replace(tmp, path)


def read_header(path: str | Path) -> dict[str, Any] | None:
    """Metadata of a family file, or None if it is missing or unreadable."""
    try:
        with np.load(path, allow_pickle=False) as data:
            header = {key: data[key].item() for key in META_KEYS}
            header["files"] = set(data.files)
            return header
    except _READ_ERRORS:
        return None


def output_is_current(path: str | Path, family: str, config: FeatureConfig) -> tuple[bool, str]:
    """Whether `path` is a complete file made with the current parameters."""
    if not Path(path).is_file():
        return False, "missing"
    header = read_header(path)
    if header is None:
        return False, "unreadable"
    if header["family"] != family:
        return False, "wrong family"
    if header["config_hash"] != config.family_hash(family):
        return False, "parameters changed"
    spec = FAMILY_ARRAYS[family]
    if not set(spec["maps"] + spec["scalars"]) <= header["files"]:
        return False, "missing arrays"
    return True, "ok"


def read_scalars(path: str | Path, family: str) -> dict[str, np.ndarray]:
    """Read only the small scalar arrays of a family file."""
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in FAMILY_ARRAYS[family]["scalars"]}


class FeatureStore:
    """Read access to saved features.

    Typical use for repeated queries on one image::

        maps = store.load_maps(image_name)
        values = maps["gabor_aggregate_energy"].sample(xs, ys)

    If `config` is given, files made with other parameters raise StaleFeatureError.
    """

    def __init__(self, output_dir: str | Path, config: FeatureConfig | None = None) -> None:
        self.output_dir = Path(output_dir)
        self.config = config

    def path(self, family: str, image_name: str) -> Path:
        return family_path(self.output_dir, family, image_name)

    def load_family(
        self, image_name: str, family: str
    ) -> tuple[dict[str, FeatureMap], dict[str, np.ndarray]]:
        path = self.path(family, image_name)
        if not path.is_file():
            raise FileNotFoundError(f"No '{family}' features for {image_name}: {path}")
        if self.config is not None:
            ok, reason = output_is_current(path, family, self.config)
            if not ok:
                raise StaleFeatureError(f"{path.name} ({family}) is not current: {reason}")
        spec = FAMILY_ARRAYS[family]
        with np.load(path, allow_pickle=False) as data:
            width, height = int(data["image_width"]), int(data["image_height"])
            stride = int(data["stride"])
            maps = {
                key: FeatureMap(key, data[key], width, height, stride) for key in spec["maps"]
            }
            scalars = {key: data[key] for key in spec["scalars"]}
        return maps, scalars

    def available_families(self, image_name: str) -> tuple[str, ...]:
        """Map-bearing families with a current file for this image."""
        found = []
        for family in FAMILIES:
            if family == "fft":
                continue
            path = self.path(family, image_name)
            if self.config is None:
                ok = path.is_file()
            else:
                ok = output_is_current(path, family, self.config)[0]
            if ok:
                found.append(family)
        return tuple(found)

    def load_maps(
        self, image_name: str, families: tuple[str, ...] | None = None
    ) -> dict[str, FeatureMap]:
        """Stored and derived maps (excluding the global FFT family).

        With families=None every available family is loaded and missing ones are
        skipped (older outputs lack the newer families). Explicitly requested
        families must exist.
        """
        out: dict[str, FeatureMap] = {}
        for family in families or self.available_families(image_name):
            maps, _ = self.load_family(image_name, family)
            out.update(maps)
            out.update(derive_maps(family, maps))
        return out

    def sample(
        self, image_name: str, map_name: str, x: Any, y: Any, **kwargs: Any
    ) -> np.ndarray:
        """Sample one named map (also 'grad_orientation', radians) at (x, y)."""
        if map_name not in MAP_TO_FAMILY:
            raise ValueError(f"Unknown map '{map_name}'. Known: {sorted(MAP_TO_FAMILY)}")
        family = MAP_TO_FAMILY[map_name]
        maps, _ = self.load_family(image_name, family)
        if map_name == "grad_orientation":
            gx = maps["grad_x"].sample(x, y, **kwargs)
            gy = maps["grad_y"].sample(x, y, **kwargs)
            return np.arctan2(gy, gx)
        if map_name in maps:
            return maps[map_name].sample(x, y, **kwargs)
        return derive_maps(family, maps)[map_name].sample(x, y, **kwargs)
