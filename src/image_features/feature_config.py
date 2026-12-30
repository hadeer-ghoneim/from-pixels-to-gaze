"""Centralized, documented parameters for Part 3 image feature extraction.

All lengths are in full-resolution image pixels. Nothing here depends on gaze data.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any

SCHEMA_VERSION = 1
BASE_FAMILIES = ("luminance", "local_contrast", "gabor", "fft", "gradients")
NEW_FAMILIES = ("orientation_contrast", "center_surround", "local_fft", "color")
# Processing order matters: a family must come after the families it depends on.
FAMILIES = BASE_FAMILIES + NEW_FAMILIES
# Derived families are computed from stored files of other families.
FAMILY_DEPENDENCIES = {"orientation_contrast": ("gabor",)}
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
class OrientationContrastConfig:
    """Center-versus-surround orientation contrast, derived from stored Gabor energy.

    PROVISIONAL: the scales are starting values for diagnostics, not final choices.

    scales_px: (center_sigma, surround_sigma) pairs in full-resolution pixels.
        Center = normalized Gaussian of center_sigma. Surround = normalized
        Gaussian of surround_sigma with weights set to zero inside radius
        inner_radius_factor * center_sigma (an annulus).
    min_energy_fraction: a location is invalid (NaN) when its center or surround
        total energy is below this fraction of the image's median total energy.
    per_wavelength: store l1 and angle difference for every wavelength in addition
        to the pooled channel (the other measures are stored pooled only).
    """

    scales_px: tuple[tuple[float, float], ...] = ((8.0, 24.0), (16.0, 48.0))
    inner_radius_factor: float = 2.0
    min_energy_fraction: float = 0.01
    per_wavelength: bool = True

    def __post_init__(self) -> None:
        if not self.scales_px:
            raise ValueError("scales_px must not be empty")
        for center, surround in self.scales_px:
            if not 0 < center < surround:
                raise ValueError("each scale needs 0 < center_sigma < surround_sigma")
        if self.inner_radius_factor < 0 or not 0 <= self.min_energy_fraction < 1:
            raise ValueError("invalid inner_radius_factor or min_energy_fraction")


@dataclass(frozen=True)
class CenterSurroundConfig:
    """Luminance center-surround contrast (PROVISIONAL scales, same pair convention
    as OrientationContrastConfig)."""

    scales_px: tuple[tuple[float, float], ...] = ((4.0, 12.0), (8.0, 24.0), (16.0, 48.0))
    inner_radius_factor: float = 2.0
    stride: int = 4

    def __post_init__(self) -> None:
        _check_stride(self.stride)
        for center, surround in self.scales_px:
            if not 0 < center < surround:
                raise ValueError("each scale needs 0 < center_sigma < surround_sigma")


@dataclass(frozen=True)
class LocalFFTConfig:
    """Windowed local FFT band energy (PROVISIONAL defaults).

    window_sizes: square windows in pixels. hop_px: spacing of window centers
    (also the storage stride). Bands are in cycles/pixel, as for the global FFT.
    min_bins_per_band: a band with fewer usable frequency bins in a window is
    stored as NaN with a validity flag, never as zero.
    """

    window_sizes: tuple[int, ...] = (32, 64, 128)
    hop_px: int = 16
    band_edges: tuple[float, float] = (1 / 32, 1 / 8)
    min_bins_per_band: int = 8
    use_window: bool = True

    def __post_init__(self) -> None:
        _check_stride(self.hop_px)
        low, high = self.band_edges
        if not 0 < low < high < 0.5:
            raise ValueError("band_edges must satisfy 0 < low < high < 0.5")
        if any(w < 8 or w % 2 for w in self.window_sizes) or not self.window_sizes:
            raise ValueError("window_sizes must be non-empty, even and >= 8")
        if self.min_bins_per_band < 1:
            raise ValueError("min_bins_per_band must be >= 1")


@dataclass(frozen=True)
class DiagnosticsConfig:
    """Settings of the scientific diagnostics (no effect on extracted features)."""

    strides: tuple[int, ...] = (1, 2, 4, 8)
    n_sample_points: int = 5000
    seed: int = 0
    orientation_step_deg: float = 2.5
    n_phases: int = 8
    shifts_px: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7)
    jpeg_qualities: tuple[int, ...] = (95, 75)
    max_images: int = 10
    # Recommendation thresholds (used by feature_diagnostics.recommend; they never
    # change any extraction parameter).
    max_nrmse: float = 0.10
    min_midpoint_ratio: float = 0.50
    min_jpeg_correlation: float = 0.90
    max_periodicity_ratio: float = 2.0
    max_phase_cv: float = 0.02
    max_nyquist_leakage: float = 1e-3

    def __post_init__(self) -> None:
        for stride in self.strides:
            _check_stride(stride)
        if self.n_sample_points < 1 or self.orientation_step_deg <= 0:
            raise ValueError("invalid diagnostics settings")




@dataclass(frozen=True)
class ColorConfig:
    """Uncalibrated computational color-opponent features from original sRGB.

    `space` selects cone-opponent-like linear RGB transforms or CIELAB. These
    representations are not calibrated measurements of retinal/LGN channels.
    """

    space: str = "cone_opponent"
    contrast_sigmas: tuple[float, ...] = (4.0, 16.0)
    stride: int = 4
    achromatic_threshold: float = 1e-3

    def __post_init__(self) -> None:
        _check_stride(self.stride)
        if self.space not in ("cone_opponent", "lab"):
            raise ValueError("color space must be 'cone_opponent' or 'lab'")
        if not self.contrast_sigmas or any(s <= 0 for s in self.contrast_sigmas):
            raise ValueError("contrast_sigmas must be non-empty and positive")
        if self.achromatic_threshold < 0:
            raise ValueError("achromatic_threshold must be non-negative")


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
    orientation_contrast: OrientationContrastConfig = field(
        default_factory=OrientationContrastConfig)
    center_surround: CenterSurroundConfig = field(default_factory=CenterSurroundConfig)
    local_fft: LocalFFTConfig = field(default_factory=LocalFFTConfig)
    color: ColorConfig = field(default_factory=ColorConfig)
    diagnostics: DiagnosticsConfig = field(default_factory=DiagnosticsConfig)

    def section(self, family: str) -> Any:
        sections = {
            "luminance": self.luminance, "local_contrast": self.contrast,
            "gabor": self.gabor, "gradients": self.gradients, "fft": self.fft,
            "orientation_contrast": self.orientation_contrast,
            "center_surround": self.center_surround, "local_fft": self.local_fft,
            "color": self.color,
        }
        if family not in sections:
            raise ValueError(f"Unknown family {family!r}; expected one of {FAMILIES}")
        return sections[family]

    def stride_for(self, family: str) -> int:
        """Storage stride of a family (0 for the global FFT descriptors).

        orientation_contrast lives on the Gabor storage grid; local_fft on its hop grid.
        """
        if family == "fft":
            return 0
        if family == "orientation_contrast":
            return int(self.gabor.stride)
        if family == "local_fft":
            return int(self.local_fft.hop_px)
        if family == "color":
            return int(self.color.stride)
        return int(self.section(family).stride)

    def family_hash(self, family: str) -> str:
        """Hash of every parameter that affects the stored values of `family`."""
        preprocessing = asdict(self.preprocessing)
        if family == "color":
            # Color conversion linearizes the retained sRGB pixels itself; luma
            # weights and the luminance linearization switch do not affect it.
            preprocessing = {
                "expected_size": preprocessing["expected_size"],
                "boundary": preprocessing["boundary"],
            }
        payload = {
            "schema": SCHEMA_VERSION,
            "preprocessing": preprocessing,
            "dtype": self.storage.dtype,
            "family": family,
            "params": asdict(self.section(family)),
        }
        if family in FAMILY_DEPENDENCIES:  # only derived families; existing hashes unchanged
            payload["depends_on"] = {dep: self.family_hash(dep) for dep in FAMILY_DEPENDENCIES[family]}
        text = json.dumps(payload, sort_keys=True)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]

    def to_dict(self) -> dict[str, Any]:
        return {"schema_version": SCHEMA_VERSION, **asdict(self)}
