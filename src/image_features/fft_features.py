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

from .feature_config import FFTConfig, LocalFFTConfig
from .image_preprocessing import block_grid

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


# ---------------------------------------------------------------------------
# Local windowed FFT (separate from the global descriptors above)
# ---------------------------------------------------------------------------
# Windows of side `ws` (even) are centered on the centers of the storage grid with
# spacing `hop_px`, so each value sits exactly on a FeatureMap cell center. The
# window's top-left corner is floor(center - ws/2 + 0.5) (exact when hop and ws are even).
# Per window: subtract the patch mean, apply a 2D Hann window (optional), FFT, and
# normalize power by (ws^2 * sum(window^2)) as in the global descriptors, so powers
# sum to the windowed variance. Bands use the same cycles/pixel edges as the global
# FFT: low (0, e1], mid (e1, e2], high (e2, 0.5].
# Boundary: the image is padded with the configured mode (reflect by default) so
# every window is complete. `local_fft_inside_fraction` gives the fraction of each
# window that lies inside the real image; values < 1 mean mirrored content.
# Validity: a band with fewer than min_bins_per_band frequency bins in a window of
# that size is not estimated. Its maps are NaN (never zero) and band_valid is 0.
# Stored values are RMS (sqrt of band power, luminance units) to stay within float16
# range; power = rms^2.
LOCAL_FFT_MAP_NAMES = ("local_fft_band_rms", "local_fft_total_rms", "local_fft_inside_fraction")


def _rfft_band_masks(ws: int, band_edges: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
    """Band masks on the rfft2 grid (weights count Hermitian-symmetric bins twice).

    Returns (masks, all_mask) with shapes (3, ws, ws//2+1) and (ws, ws//2+1); the
    sum of a mask equals the number of bins of the full spectrum it covers.
    """
    fy = np.fft.fftfreq(ws)[:, None]
    fx = np.fft.rfftfreq(ws)[None, :]
    radial = np.hypot(fy, fx)
    weight = np.full(ws // 2 + 1, 2.0)
    weight[0] = 1.0
    weight[-1] = 1.0  # Nyquist column (ws even)
    weight = weight[None, :] * np.ones((ws, 1))
    edges = (0.0, *band_edges, NYQUIST)
    masks = np.stack([((radial > lo) & (radial <= hi)) * weight
                      for lo, hi in zip(edges[:-1], edges[1:])])
    return masks, masks.sum(axis=0)


def local_band_bin_counts(ws: int, band_edges: tuple[float, float]) -> np.ndarray:
    """Number of full-spectrum frequency bins in each band for a window of side ws."""
    masks, _ = _rfft_band_masks(ws, band_edges)
    return masks.sum(axis=(1, 2)).astype(int)


def local_fft_features(
    lum: np.ndarray, config: LocalFFTConfig, boundary: str = "reflect"
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Local multi-scale band RMS maps on the hop grid; returns (maps, scalars)."""
    lum = np.asarray(lum, dtype=np.float64)
    h, w = lum.shape
    hop = config.hop_px
    ys0, ys1 = block_grid(h, hop)
    xs0, xs1 = block_grid(w, hop)
    cy, cx = (ys0 + ys1) / 2.0, (xs0 + xs1) / 2.0
    n_y, n_x = cy.size, cx.size
    sizes = config.window_sizes
    pad = max(sizes) // 2 + 1
    padded = np.pad(lum, pad, mode=boundary)

    band_rms = np.full((len(sizes), 3, n_y, n_x), np.nan, dtype=np.float32)
    total_rms = np.zeros((len(sizes), n_y, n_x), dtype=np.float32)
    inside = np.zeros((len(sizes), n_y, n_x), dtype=np.float32)
    counts = np.zeros((len(sizes), 3), dtype=int)

    for k, ws in enumerate(sizes):
        masks, all_mask = _rfft_band_masks(ws, config.band_edges)
        counts[k] = masks.sum(axis=(1, 2)).astype(int)
        valid = counts[k] >= config.min_bins_per_band
        window = hann_window_2d(ws, ws) if config.use_window else np.ones((ws, ws))
        norm = ws * ws * np.sum(window ** 2)
        tops = np.floor(cy - ws / 2.0 + 0.5).astype(int)
        lefts = np.floor(cx - ws / 2.0 + 0.5).astype(int)
        rows_in = np.clip(np.minimum(tops + ws, h) - np.maximum(tops, 0), 0, ws) / ws
        cols_in = np.clip(np.minimum(lefts + ws, w) - np.maximum(lefts, 0), 0, ws) / ws
        inside[k] = (rows_in[:, None] * cols_in[None, :]).astype(np.float32)

        for iy in range(n_y):
            slab = padded[tops[iy] + pad: tops[iy] + pad + ws]
            patches = np.stack([slab[:, l + pad: l + pad + ws] for l in lefts])
            patches = (patches - patches.mean(axis=(1, 2), keepdims=True)) * window
            spectrum = np.fft.rfft2(patches)
            power = (spectrum.real ** 2 + spectrum.imag ** 2) / norm
            total_rms[k, iy] = np.sqrt((power * all_mask).sum(axis=(1, 2)))
            for b in range(3):
                if valid[b]:
                    band_rms[k, b, iy] = np.sqrt((power * masks[b]).sum(axis=(1, 2)))

    maps = {
        "local_fft_band_rms": band_rms,
        "local_fft_total_rms": total_rms,
        "local_fft_inside_fraction": inside,
    }
    valid_flags = (counts >= config.min_bins_per_band).astype(np.int8)
    scalars = {
        "window_sizes": np.asarray(sizes, dtype=int),
        "hop_px": np.asarray(hop),
        "band_edges": np.asarray((0.0, *config.band_edges, NYQUIST)),
        "band_bin_counts": counts,
        "band_valid": valid_flags,
        "global_mean_band_rms": np.array([
            [np.nanmean(band_rms[k, b]) if valid_flags[k, b] else np.nan for b in range(3)]
            for k in range(len(sizes))]),
    }
    return maps, scalars
