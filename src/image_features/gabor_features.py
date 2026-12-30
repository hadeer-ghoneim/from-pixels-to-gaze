"""Simplified V1-inspired Gabor filter bank (not a model of biological V1).

Conventions
-----------
* Coordinates: x to the right (columns), y downward (rows).
* Orientation theta is the direction of the carrier's wave vector, measured
  from +x toward +y (clockwise on screen). theta = 0 is a carrier varying
  horizontally (vertical stripes); theta = 90 deg varies vertically
  (horizontal stripes). theta_k = k * 180 / n_orientations degrees.
* Complex kernel (quadrature pair, phases 0 and pi/2):
      g = exp(-(x'^2 + gamma^2 y'^2) / (2 sigma^2)) * exp(i 2 pi x' / wavelength)
      x' = x cos(theta) + y sin(theta),  y' = -x sin(theta) + y cos(theta)
  The real (even) part has its mean removed so the kernel sums to zero
  (constant images give zero response). The kernel is divided by the sum of
  the envelope, so a unit-amplitude grating at the preferred frequency and
  orientation gives a response magnitude of about 0.5.
* sigma = wavelength * (1/pi) * sqrt(ln2/2) * (2^b + 1) / (2^b - 1), b = bandwidth
  in octaves (b = 1 gives sigma = 0.562 * wavelength).
* Kernel size (2R + 1)^2, R = ceil(truncate_sigmas * sigma / gamma).
* Boundary: the image is padded (default reflect) by the largest kernel radius
  before FFT convolution and cropped back, so outputs have the input size.
* Energy = |response| = sqrt(even^2 + odd^2) (quadrature amplitude, phase
  invariant). Amplitudes are not normalized across frequencies.
"""
from __future__ import annotations

from collections.abc import Iterator

import numpy as np
from scipy import fft as sp_fft

from .feature_config import GaborConfig
from .feature_maps import FeatureMap
from .image_preprocessing import block_mean


def gabor_sigma(wavelength: float, bandwidth_octaves: float = 1.0) -> float:
    """Envelope sigma (px) along the carrier for a given frequency bandwidth."""
    ratio = (2.0 ** bandwidth_octaves + 1.0) / (2.0 ** bandwidth_octaves - 1.0)
    return float(wavelength / np.pi * np.sqrt(np.log(2.0) / 2.0) * ratio)


def orientation_angles_deg(n_orientations: int) -> np.ndarray:
    """Orientations in degrees, 0 <= theta < 180."""
    return np.arange(n_orientations) * 180.0 / n_orientations


def kernel_radius(wavelength: float, config: GaborConfig) -> int:
    sigma = gabor_sigma(wavelength, config.bandwidth_octaves)
    return int(np.ceil(config.truncate_sigmas * sigma / config.aspect_ratio))


def make_gabor_kernel(wavelength: float, theta_rad: float, config: GaborConfig) -> np.ndarray:
    """Complex Gabor kernel, shape (2R+1, 2R+1), complex128."""
    sigma = gabor_sigma(wavelength, config.bandwidth_octaves)
    radius = kernel_radius(wavelength, config)
    offsets = np.arange(-radius, radius + 1, dtype=np.float64)
    y, x = np.meshgrid(offsets, offsets, indexing="ij")
    xp = x * np.cos(theta_rad) + y * np.sin(theta_rad)
    yp = -x * np.sin(theta_rad) + y * np.cos(theta_rad)
    envelope = np.exp(-(xp ** 2 + (config.aspect_ratio * yp) ** 2) / (2 * sigma ** 2))
    phase = 2 * np.pi * xp / wavelength
    even = envelope * np.cos(phase)
    even -= envelope * even.sum() / envelope.sum()
    odd = envelope * np.sin(phase)
    return (even + 1j * odd) / envelope.sum()


def next_fast_len(n: int) -> int:
    """Smallest integer >= n whose only prime factors are 2, 3 and 5."""
    while True:
        m = n
        for p in (2, 3, 5):
            while m % p == 0:
                m //= p
        if m == 1:
            return n
        n += 1


class GaborBank:
    """Gabor filter bank applied by FFT convolution.

    Kernel spectra are cached per padded shape (about 20 MB per filter at
    1680 x 1050 in complex64) unless `cache_kernel_ffts` is False.
    """

    def __init__(
        self, config: GaborConfig, boundary: str = "reflect", cache_kernel_ffts: bool = True
    ) -> None:
        self.config = config
        self.boundary = boundary
        self.cache_kernel_ffts = cache_kernel_ffts
        self.thetas_deg = orientation_angles_deg(config.n_orientations)
        self.wavelengths = np.asarray(config.wavelengths_px, dtype=np.float64)
        self.sigmas = np.asarray(
            [gabor_sigma(w, config.bandwidth_octaves) for w in self.wavelengths]
        )
        self.kernels = [
            [make_gabor_kernel(w, np.deg2rad(t), config) for w in self.wavelengths]
            for t in self.thetas_deg
        ]
        self.max_radius = max(kernel_radius(w, config) for w in self.wavelengths)
        self._spectra: dict[tuple[int, int], np.ndarray] = {}

    @property
    def shape(self) -> tuple[int, int]:
        """(n_orientations, n_frequencies)."""
        return len(self.thetas_deg), len(self.wavelengths)

    def _kernel_spectrum(self, o: int, f: int, padded_shape: tuple[int, int]) -> np.ndarray:
        kernel = self.kernels[o][f]
        size = kernel.shape[0]
        radius = size // 2
        buffer = np.zeros(padded_shape, dtype=np.complex128)
        buffer[:size, :size] = kernel
        buffer = np.roll(buffer, (-radius, -radius), axis=(0, 1))  # center at index 0
        return sp_fft.fft2(buffer, workers=-1)

    def _spectra_for(self, padded_shape: tuple[int, int]) -> np.ndarray | None:
        if not self.cache_kernel_ffts:
            return None
        if padded_shape not in self._spectra:
            n_o, n_f = self.shape
            stack = np.empty((n_o, n_f) + padded_shape, dtype=np.complex64)
            for o in range(n_o):
                for f in range(n_f):
                    stack[o, f] = self._kernel_spectrum(o, f, padded_shape)
            self._spectra = {padded_shape: stack}  # keep only the latest shape
        return self._spectra[padded_shape]

    def _amplitudes(self, lum: np.ndarray) -> Iterator[tuple[int, int, np.ndarray]]:
        """Yield (orientation, frequency, full-resolution amplitude), one filter at a time."""
        lum = np.asarray(lum, dtype=np.float64)
        if lum.ndim != 2 or min(lum.shape) < 2:
            raise ValueError("Image must be 2-D and at least 2 x 2 pixels")
        h, w = lum.shape
        r = self.max_radius
        ph, pw = next_fast_len(h + 2 * r), next_fast_len(w + 2 * r)
        padded = np.pad(lum, ((r, ph - h - r), (r, pw - w - r)), mode=self.boundary)
        spectrum = sp_fft.fft2(padded, workers=-1)
        spectra = self._spectra_for((ph, pw))
        n_o, n_f = self.shape
        for o in range(n_o):
            for f in range(n_f):
                kernel_spectrum = (
                    spectra[o, f] if spectra is not None
                    else self._kernel_spectrum(o, f, (ph, pw))
                )
                response = sp_fft.ifft2(spectrum * kernel_spectrum, workers=-1)
                yield o, f, np.abs(response[r:r + h, r:r + w]).astype(np.float32)

    def energy_maps(self, lum: np.ndarray, stride: int = 1) -> tuple[np.ndarray, np.ndarray]:
        """Return (energy, global_mean).

        energy: (n_orientations, n_frequencies, H', W') float32, block-averaged
        by `stride`. global_mean: (n_orientations, n_frequencies) mean full-
        resolution energy.
        """
        grid = block_mean(np.zeros(np.shape(lum), dtype=np.float32), stride).shape
        energy = np.empty(self.shape + grid, dtype=np.float32)
        global_mean = np.empty(self.shape, dtype=np.float64)
        for o, f, amplitude in self._amplitudes(lum):
            global_mean[o, f] = amplitude.mean(dtype=np.float64)
            energy[o, f] = block_mean(amplitude, stride)
        return energy, global_mean

    def sample_energy(self, lum: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Energy at image coordinates from the full-resolution responses.

        Returns (n_orientations, n_frequencies, n_points). No map is stored, so
        there is no stride error. Coordinates outside the image give NaN.
        """
        x = np.asarray(x, dtype=np.float64).ravel()
        y = np.asarray(y, dtype=np.float64).ravel()
        if x.shape != y.shape:
            raise ValueError("x and y must have the same length")
        h, w = np.shape(lum)
        values = np.empty(self.shape + (x.size,), dtype=np.float32)
        for o, f, amplitude in self._amplitudes(lum):
            values[o, f] = FeatureMap("gabor", amplitude, w, h, 1).sample(x, y)
        return values


def orientation_energy(energy: np.ndarray) -> np.ndarray:
    """Mean over frequencies: (n_orientations, H', W')."""
    return np.asarray(energy, dtype=np.float32).mean(axis=1)


def frequency_energy(energy: np.ndarray) -> np.ndarray:
    """Mean over orientations: (n_frequencies, H', W')."""
    return np.asarray(energy, dtype=np.float32).mean(axis=0)


def aggregate_energy(energy: np.ndarray) -> np.ndarray:
    """Mean over all filters: (H', W')."""
    return np.asarray(energy, dtype=np.float32).mean(axis=(0, 1))


def extract_gabor_features(
    lum: np.ndarray, bank: GaborBank, stride: int
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Return (maps, scalars) with the full 8 x 4 energy stack stored once.

    Orientation, frequency and aggregate maps are derived from it on load
    (no duplicated arrays on disk).
    """
    energy, global_mean = bank.energy_maps(lum, stride)
    scalars = {
        "global_mean_energy": global_mean,
        "wavelengths_px": bank.wavelengths,
        "orientations_deg": bank.thetas_deg,
        "sigmas_px": bank.sigmas,
    }
    return {"gabor_energy": energy}, scalars
