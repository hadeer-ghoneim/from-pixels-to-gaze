"""Centralized, documented parameters for Part 3 image feature extraction.

All lengths are in full-resolution image pixels. Nothing here depends on gaze data.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any

SCHEMA_VERSION = 1
FAMILIES = ("luminance", "local_contrast", "gabor", "fft", "gradients")
BOUNDARY_MODES = ("reflect", "symmetric", "edge", "constant")
STORAGE_DTYPES = ("float16", "float32")


def _check_stride(stride: int) -> None:
    if not isinstance(stride, int) or stride < 1:
        raise ValueError(f"stride must be a positive integer, got {stride!r}")


@dataclass(frozen=True)
class PreprocessingConfig:
    """Image loading and luminance conversion.

    expected_size: (width, height). Images with another size raise an error and
        are never resized, so the fixation coordinate geometry is preserved.
        None disables the check.
    linearize_srgb: False (default) computes luma from sRGB-encoded values in
        [0, 1] using Rec. 709 weights; True linearizes first (relative luminance).
    boundary: np.pad mode for all filtering (reflect = mirror without repeating
        the edge pixel).
    """

    expected_size: tuple[int, int] | None = (1680, 1050)
    linearize_srgb: bool = False
    luminance_weights: tuple[float, float, float] = (0.2126, 0.7152, 0.0722)
    boundary: str = "reflect"

    def __post_init__(self) -> None:
        if self.boundary not in BOUNDARY_MODES:
            raise ValueError(f"boundary must be one of {BOUNDARY_MODES}")
        if len(self.luminance_weights) != 3:
            raise ValueError("luminance_weights needs three values")


@dataclass(frozen=True)
class LuminanceConfig:
    """Pixel luminance and Gaussian-weighted local mean luminance."""

    local_sigmas: tuple[float, ...] = (4.0, 16.0)
    stride: int = 4

    def __post_init__(self) -> None:
        _check_stride(self.stride)
        if any(s <= 0 for s in self.local_sigmas):
            raise ValueError("local_sigmas must be positive")


@dataclass(frozen=True)
class ContrastConfig:
    """Gaussian-weighted local standard deviation of luminance."""

    sigmas: tuple[float, ...] = (4.0, 16.0)
    stride: int = 4

    def __post_init__(self) -> None:
        _check_stride(self.stride)
        if not self.sigmas or any(s <= 0 for s in self.sigmas):
            raise ValueError("sigmas must be non-empty and positive")


@dataclass(frozen=True)
class GaborConfig:
    """Simplified V1-inspired Gabor bank (not a model of biological V1).

    n_orientations: orientations theta_k = k * 180 / n degrees, k = 0..n-1.
    wavelengths_px: carrier wavelengths (spatial frequency = 1 / wavelength
        cycles per pixel; the default 4, 8, 16, 32 px is 0.25 ... 0.03125 c/px).
    bandwidth_octaves: full-width half-height frequency bandwidth, which sets
        the envelope sigma along the carrier from the wavelength.
    aspect_ratio: gamma. Envelope sigma across the carrier direction is
        sigma / gamma (gamma < 1 gives an envelope elongated along the stripes).
    truncate_sigmas: kernel half-size = ceil(truncate * sigma / gamma).
    stride: storage block-averaging factor for the stored energy maps.
    """

    n_orientations: int = 8
    wavelengths_px: tuple[float, ...] = (4.0, 8.0, 16.0, 32.0)
    bandwidth_octaves: float = 1.0
    aspect_ratio: float = 0.5
    truncate_sigmas: float = 3.0
    stride: int = 8

    def __post_init__(self) -> None:
        _check_stride(self.stride)
        if self.n_orientations < 1:
            raise ValueError("n_orientations must be >= 1")
        if not self.wavelengths_px or any(w < 2.0 for w in self.wavelengths_px):
            raise ValueError("wavelengths must be >= 2 px (Nyquist)")
        if self.bandwidth_octaves <= 0 or self.aspect_ratio <= 0:
            raise ValueError("bandwidth_octaves and aspect_ratio must be positive")


@dataclass(frozen=True)
class GradientConfig:
    """Sobel gradients of the luminance image."""

    stride: int = 4

    def __post_init__(self) -> None:
        _check_stride(self.stride)


@dataclass(frozen=True)
class FFTConfig:
    """Global (whole-image) spectral descriptors; frequencies in cycles/pixel.

    band_edges: inner edges of the low/mid/high bands. Defaults give
        low (0, 1/32], mid (1/32, 1/8], high (1/8, 0.5] (0.5 = Nyquist).
    slope_range: radial frequency range used for the log-log spectral slope.
    """

    n_radial_bins: int = 32
    band_edges: tuple[float, float] = (1 / 32, 1 / 8)
    slope_range: tuple[float, float] = (0.01, 0.25)
    use_window: bool = True

    def __post_init__(self) -> None:
        low, high = self.band_edges
        if not 0 < low < high < 0.5:
            raise ValueError("band_edges must satisfy 0 < low < high < 0.5")
        if self.n_radial_bins < 4:
            raise ValueError("n_radial_bins must be >= 4")


@dataclass(frozen=True)
class StorageConfig:
    """Stored map precision. float16 keeps ~3 significant digits."""

    dtype: str = "float16"
    compress: bool = True

    def __post_init__(self) -> None:
        if self.dtype not in STORAGE_DTYPES:
            raise ValueError(f"dtype must be one of {STORAGE_DTYPES}")


@dataclass(frozen=True)
class FeatureConfig:
    """All extraction parameters."""

    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    luminance: LuminanceConfig = field(default_factory=LuminanceConfig)
    contrast: ContrastConfig = field(default_factory=ContrastConfig)
    gabor: GaborConfig = field(default_factory=GaborConfig)
    gradients: GradientConfig = field(default_factory=GradientConfig)
    fft: FFTConfig = field(default_factory=FFTConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)

    def section(self, family: str) -> Any:
        sections = {
            "luminance": self.luminance, "local_contrast": self.contrast,
            "gabor": self.gabor, "gradients": self.gradients, "fft": self.fft,
        }
        if family not in sections:
            raise ValueError(f"Unknown family {family!r}; expected one of {FAMILIES}")
        return sections[family]

    def stride_for(self, family: str) -> int:
        """Storage stride of a family (0 for the global FFT descriptors)."""
        return 0 if family == "fft" else int(self.section(family).stride)

    def family_hash(self, family: str) -> str:
        """Hash of every parameter that affects the stored values of `family`."""
        payload = {
            "schema": SCHEMA_VERSION,
            "preprocessing": asdict(self.preprocessing),
            "dtype": self.storage.dtype,
            "family": family,
            "params": asdict(self.section(family)),
        }
        text = json.dumps(payload, sort_keys=True)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]

    def to_dict(self) -> dict[str, Any]:
        return {"schema_version": SCHEMA_VERSION, **asdict(self)}
