"""Local contrast: Gaussian-weighted local standard deviation of luminance.

contrast(x, y) = sqrt(G*(L^2) - (G*L)^2), with G a normalized Gaussian of the
given sigma (pixels). Values are in luminance units ([0, 0.5] at most).
Boundaries follow the configured padding mode.
"""
from __future__ import annotations

import numpy as np

from .feature_config import CenterSurroundConfig, ContrastConfig
from .gabor_features import next_fast_len
from .image_preprocessing import block_mean, gaussian_filter
from .orientation_contrast import center_surround_kernels


def local_std(lum: np.ndarray, sigma: float, boundary: str = "reflect") -> np.ndarray:
    """Local standard deviation map (H, W), float32, never negative.

    The global mean is subtracted first and float64 is used to limit
    cancellation error; constant images give exactly zero.
    """
    lum = np.asarray(lum, dtype=np.float64)
    centered = lum - lum.mean()
    mean = gaussian_filter(centered, sigma, boundary)
    mean_sq = gaussian_filter(centered * centered, sigma, boundary)
    return np.sqrt(np.maximum(mean_sq - mean * mean, 0.0)).astype(np.float32)


def extract_contrast_features(
    lum: np.ndarray, config: ContrastConfig, boundary: str = "reflect"
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Return (maps, scalars) with maps shaped (n_sigmas, H', W')."""
    full = np.stack([local_std(lum, s, boundary) for s in config.sigmas])
    scalars = {
        "global_mean_contrast": full.reshape(full.shape[0], -1).mean(axis=1, dtype=np.float64),
        "sigmas": np.asarray(config.sigmas, dtype=np.float64),
    }
    return {"local_contrast": block_mean(full, config.stride)}, scalars


# ---------------------------------------------------------------------------
# Multi-scale center-surround contrast
# ---------------------------------------------------------------------------
# Definitions (sigmas in full-resolution pixels; one (center, surround) pair per scale)
#   Center weights  c(r) = Gaussian(r; sigma_c), normalized to sum 1.
#   Surround weights s(r) = Gaussian(r; sigma_s) * [r >= inner_radius_factor * sigma_c],
#                     normalized to sum 1 (an annulus: the center region is excluded).
#   Both kernels are truncated radially at r = 3 * sigma_s and applied by FFT convolution with the
#   configured boundary padding (default reflect), so maps keep the image size.
#   With L the luminance, C = c * L and S = s * L (weighted means):
#     dog_signed         = C - S                     (luminance units, signed)
#     dog_abs            = |C - S|                   (computed before block averaging)
#     cs_contrast_center = sqrt(c * L^2 - C^2)       (weighted std around the center mean)
#     cs_contrast_surround = sqrt(s * L^2 - S^2)     (weighted std around the surround mean)
#   Derived on load (feature_maps): center minus surround contrast, and the log ratio.
CS_MAP_NAMES = ("dog_signed", "dog_abs", "cs_contrast_center", "cs_contrast_surround")


def center_surround_fullres(
    lum: np.ndarray, config: CenterSurroundConfig, boundary: str = "reflect"
) -> dict[str, np.ndarray]:
    """Full-resolution center-surround maps, each (n_scales, H, W) float32."""
    x = np.asarray(lum, dtype=np.float64)
    x = x - x.mean()  # both measures are invariant to a constant offset; this limits cancellation
    h, w = x.shape
    radius = max(1, int(np.ceil(3 * max(s for _, s in config.scales_px))))
    ph, pw = next_fast_len(h + 2 * radius), next_fast_len(w + 2 * radius)
    pad = ((radius, ph - h - radius), (radius, pw - w - radius))
    spec_l = np.fft.rfft2(np.pad(x, pad, mode=boundary))
    spec_l2 = np.fft.rfft2(np.pad(x * x, pad, mode=boundary))

    def apply(spec: np.ndarray, kernel: np.ndarray) -> np.ndarray:
        r = kernel.shape[0] // 2
        buffer = np.zeros((ph, pw))
        buffer[: kernel.shape[0], : kernel.shape[1]] = kernel
        buffer = np.roll(buffer, (-r, -r), axis=(0, 1))
        out = np.fft.irfft2(spec * np.fft.rfft2(buffer), s=(ph, pw))
        return out[radius:radius + h, radius:radius + w]

    maps: dict[str, list[np.ndarray]] = {name: [] for name in CS_MAP_NAMES}
    for center_sigma, surround_sigma in config.scales_px:
        kc, ks = center_surround_kernels(center_sigma, surround_sigma, 1, config.inner_radius_factor)
        mean_c, mean_s = apply(spec_l, kc), apply(spec_l, ks)
        sq_c, sq_s = apply(spec_l2, kc), apply(spec_l2, ks)
        dog = mean_c - mean_s
        maps["dog_signed"].append(dog)
        maps["dog_abs"].append(np.abs(dog))
        maps["cs_contrast_center"].append(np.sqrt(np.maximum(sq_c - mean_c ** 2, 0.0)))
        maps["cs_contrast_surround"].append(np.sqrt(np.maximum(sq_s - mean_s ** 2, 0.0)))
    return {k: np.stack(v).astype(np.float32) for k, v in maps.items()}


def extract_center_surround_features(
    lum: np.ndarray, config: CenterSurroundConfig, boundary: str = "reflect"
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Return (maps, scalars), maps block-averaged by config.stride."""
    full = center_surround_fullres(lum, config, boundary)
    scalars = {
        "scales_px": np.asarray(config.scales_px, dtype=np.float64),
        "global_mean_dog_abs": full["dog_abs"].reshape(full["dog_abs"].shape[0], -1).mean(
            axis=1, dtype=np.float64),
    }
    return {k: block_mean(v, config.stride) for k, v in full.items()}, scalars
