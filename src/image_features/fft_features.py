"""Global frequency-domain descriptors (whole image, not local maps).

These describe an image as a whole and must not be treated as pixel-level
features.

Definitions
-----------
* Frequencies are in cycles/pixel; Nyquist = 0.5. Radial frequency is
  sqrt(fx^2 + fy^2); only 0 < f <= 0.5 is used (corner frequencies > 0.5 and
  DC are excluded).
* Input: luminance minus its mean, multiplied by a 2D Hann window (optional) to
  reduce edge leakage.
* Power = |FFT|^2 / (N * sum(window^2)), so the summed power approximates the
  luminance variance. Bands and bins are reported on this scale.
* Bands (config.band_edges): low (0, e1], mid (e1, e2], high (e2, 0.5].
  band_power_fraction divides by the total power in 0 < f <= 0.5 and is NaN
  for images with no power (e.g. constant images).
* Radial profile: n equal-width bins over (0, 0.5], mean power per bin.
* Spectral slope: least-squares slope of log10(power) vs log10(frequency) over
  bins inside config.slope_range.
"""
from __future__ import annotations

import numpy as np

from .feature_config import FFTConfig

NYQUIST = 0.5
BAND_NAMES = ("low", "mid", "high")


def hann_window_2d(h: int, w: int) -> np.ndarray:
    """Separable Hann window (all ones along an axis of length 1)."""
    def axis(n: int) -> np.ndarray:
        return np.ones(1) if n == 1 else np.hanning(n)
    return np.outer(axis(h), axis(w))


def frequency_grid(h: int, w: int) -> np.ndarray:
    """Radial frequency (cycles/pixel) in unshifted FFT layout, shape (H, W)."""
    fy = np.fft.fftfreq(h)
    fx = np.fft.fftfreq(w)
    return np.hypot(fy[:, None], fx[None, :])


def fft_power_spectrum(lum: np.ndarray, use_window: bool = True) -> np.ndarray:
    """Normalized 2D power spectrum in unshifted layout, shape (H, W)."""
    lum = np.asarray(lum, dtype=np.float64)
    h, w = lum.shape
    window = hann_window_2d(h, w) if use_window else np.ones((h, w))
    spectrum = np.fft.fft2((lum - lum.mean()) * window)
    return np.abs(spectrum) ** 2 / (h * w * np.sum(window ** 2))


def radial_profile(
    power: np.ndarray, n_bins: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (bin_centers, mean_power, counts); empty bins give NaN power."""
    freq = frequency_grid(*power.shape)
    valid = (freq > 0) & (freq <= NYQUIST)
    index = np.minimum((freq[valid] / NYQUIST * n_bins).astype(int), n_bins - 1)
    sums = np.bincount(index, weights=power[valid], minlength=n_bins)
    counts = np.bincount(index, minlength=n_bins)
    mean = np.full(n_bins, np.nan)
    np.divide(sums, counts, out=mean, where=counts > 0)
    centers = (np.arange(n_bins) + 0.5) * NYQUIST / n_bins
    return centers, mean, counts


def band_powers(power: np.ndarray, band_edges: tuple[float, float]) -> np.ndarray:
    """Summed power in the low, mid and high bands."""
    freq = frequency_grid(*power.shape)
    edges = (0.0, *band_edges, NYQUIST)
    return np.array([
        power[(freq > lo) & (freq <= hi)].sum() for lo, hi in zip(edges[:-1], edges[1:])
    ])


def spectral_slope(
    centers: np.ndarray, profile: np.ndarray, freq_range: tuple[float, float]
) -> float:
    """Log-log slope of the radial profile (NaN with fewer than 3 usable bins)."""
    use = (
        (centers >= freq_range[0]) & (centers <= freq_range[1])
        & np.isfinite(profile) & (profile > 0)
    )
    if use.sum() < 3:
        return float("nan")
    return float(np.polyfit(np.log10(centers[use]), np.log10(profile[use]), 1)[0])


def extract_fft_features(lum: np.ndarray, config: FFTConfig) -> dict[str, np.ndarray]:
    """Return the global spectral descriptors (all stored as arrays)."""
    power = fft_power_spectrum(lum, config.use_window)
    centers, profile, counts = radial_profile(power, config.n_radial_bins)
    bands = band_powers(power, config.band_edges)
    total = float(bands.sum())
    fractions = bands / total if total > 0 else np.full(3, np.nan)
    return {
        "radial_freq": centers,
        "radial_power": profile,
        "radial_counts": counts,
        "band_edges": np.asarray((0.0, *config.band_edges, NYQUIST)),
        "band_power": bands,
        "band_power_fraction": fractions,
        "total_power": np.asarray(total),
        "spectral_slope": np.asarray(spectral_slope(centers, profile, config.slope_range)),
    }
