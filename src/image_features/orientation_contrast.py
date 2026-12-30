"""Center-versus-surround orientation contrast from Gabor orientation energy.

Input is the stored Gabor energy stack E[k, f, y, x] (orientation k, wavelength f)
on the storage grid. Nothing is recomputed from the image.

Orientation is axial (period 180 degrees), so angles use the doubled-angle
representation: z = sum_k E_k * exp(i * 2 * theta_k). The dominant orientation
is arg(z) / 2 (mod 180), the coherence is |z| / sum_k E_k (0 = no preferred
orientation, 1 = a single orientation), and the difference between two
orientations is the shortest axial distance, in [0, 90] degrees.

Center and surround (per scale pair, sigma in full-resolution pixels)
----------------------------------------------------------------------
* center C_k = normalized Gaussian (center_sigma) average of E_k.
* surround S_k = normalized annular Gaussian (surround_sigma) average of E_k,
  with weights set to zero at radius < inner_radius_factor * center_sigma.
* Kernels are evaluated at storage-grid spacing, truncated radially at 3 * surround_sigma;
  the partial last storage cell
  is treated as a full cell (a small approximation at the border).
* Boundary: reflect padding on the storage grid.

Measures
--------
* l1 (primary): 0.5 * sum_k |c_k - s_k| with c = C / sum(C), s = S / sum(S).
  Both vectors sum to 1, so l1 lies in [0, 1] and describes a change in the
  orientation distribution independent of total energy. It is not graded by
  angular distance: orientations 22.5 and 90 degrees apart can score alike.
* angle_diff_deg (secondary): axial difference of dominant orientations.
  It is only meaningful where both coherences are clearly above noise.
* coherence_center / coherence_surround: reported so the angle can be judged.
* energy_contrast: log(sum(C) / sum(S)), kept separate from l1.
Locations where sum(C) or sum(S) is below min_energy_fraction times the median
total energy of the image are NaN (never zero).

Channel 0 of the per-wavelength axis pools wavelengths by summing energy
before normalizing; channels 1.. are the individual wavelengths.
"""
from __future__ import annotations

import numpy as np

from .feature_config import OrientationContrastConfig


# ---------------------------------------------------------------- circular math
def doubled_angle_vector(energy: np.ndarray, thetas_deg: np.ndarray, axis: int = 0) -> np.ndarray:
    """z = sum_k E_k exp(i 2 theta_k) along `axis` (complex)."""
    energy = np.asarray(energy, dtype=np.float64)
    phase = np.exp(2j * np.deg2rad(np.asarray(thetas_deg, dtype=np.float64)))
    shape = [1] * energy.ndim
    shape[axis] = -1
    return (energy * phase.reshape(shape)).sum(axis=axis)


def dominant_orientation_deg(z: np.ndarray) -> np.ndarray:
    """Dominant orientation in [0, 180) degrees from the doubled-angle vector."""
    return np.mod(np.degrees(0.5 * np.angle(z)), 180.0)


def orientation_difference_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Shortest axial distance between orientations, in [0, 90] degrees."""
    d = np.mod(np.abs(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)), 180.0)
    return np.minimum(d, 180.0 - d)


def coherence(z: np.ndarray, total: np.ndarray) -> np.ndarray:
    """|z| / total energy; NaN where total <= 0."""
    z, total = np.asarray(z), np.asarray(total, dtype=np.float64)
    out = np.full(total.shape, np.nan)
    np.divide(np.abs(z), total, out=out, where=total > 0)
    return out


def normalized_l1(center: np.ndarray, surround: np.ndarray, axis: int = 0) -> np.ndarray:
    """0.5 * sum |c - s| after normalizing each vector to unit sum; NaN if a sum is <= 0."""
    center = np.asarray(center, dtype=np.float64)
    surround = np.asarray(surround, dtype=np.float64)
    sc, ss = center.sum(axis=axis, keepdims=True), surround.sum(axis=axis, keepdims=True)
    ok = (sc > 0) & (ss > 0)
    c = np.divide(center, sc, out=np.zeros_like(center), where=ok)
    s = np.divide(surround, ss, out=np.zeros_like(surround), where=ok)
    out = 0.5 * np.abs(c - s).sum(axis=axis)
    return np.where(np.squeeze(ok, axis=axis), out, np.nan)


# ------------------------------------------------------------------ kernels
def center_surround_kernels(
    center_sigma_px: float, surround_sigma_px: float, stride: int, inner_radius_factor: float
) -> tuple[np.ndarray, np.ndarray]:
    """Normalized 2D center and annular surround kernels on a grid of spacing `stride` px.

    Both kernels are truncated radially at 3 * surround_sigma_px (square array,
    zero weight outside that radius).
    """
    radius = max(1, int(np.ceil(3 * surround_sigma_px / stride)))
    offsets = np.arange(-radius, radius + 1) * float(stride)
    r = np.hypot(offsets[:, None], offsets[None, :])
    support = r <= 3.0 * surround_sigma_px  # radial truncation at 3 * surround sigma
    center = np.exp(-0.5 * (r / center_sigma_px) ** 2) * support
    surround = (np.exp(-0.5 * (r / surround_sigma_px) ** 2)
                * (r >= inner_radius_factor * center_sigma_px) * support)
    if surround.sum() <= 0:
        raise ValueError("Surround kernel has no weight; adjust sigmas or inner_radius_factor")
    return center / center.sum(), surround / surround.sum()


def filter_stack(arr: np.ndarray, kernel: np.ndarray, mode: str = "reflect") -> np.ndarray:
    """Apply a symmetric 2D kernel over the last two axes (FFT, padded, same shape)."""
    arr = np.asarray(arr, dtype=np.float64)
    r0, r1 = kernel.shape[0] // 2, kernel.shape[1] // 2
    h, w = arr.shape[-2:]
    padded = np.pad(arr, [(0, 0)] * (arr.ndim - 2) + [(r0, r0), (r1, r1)], mode=mode)
    ph, pw = padded.shape[-2:]
    buffer = np.zeros((ph, pw))
    buffer[: kernel.shape[0], : kernel.shape[1]] = kernel
    buffer = np.roll(buffer, (-r0, -r1), axis=(0, 1))
    out = np.fft.irfft2(np.fft.rfft2(padded) * np.fft.rfft2(buffer), s=(ph, pw))
    return out[..., r0:r0 + h, r1:r1 + w]


# ---------------------------------------------------------------- main routine
def orientation_contrast_maps(
    energy: np.ndarray,
    thetas_deg: np.ndarray,
    stride: int,
    config: OrientationContrastConfig,
    boundary: str = "reflect",
) -> dict[str, np.ndarray]:
    """Orientation contrast maps for every scale pair.

    energy: (n_orientations, n_frequencies, H', W'). Returns arrays of shape
    (n_scales, 1 + n_frequencies, H', W') under the keys l1, angle_diff_deg,
    coherence_center, coherence_surround, energy_contrast (see module docstring).
    """
    energy = np.asarray(energy, dtype=np.float64)
    if energy.ndim != 4 or energy.shape[0] != len(thetas_deg):
        raise ValueError("energy must have shape (n_orientations, n_frequencies, H, W)")
    if (energy < 0).any() or not np.isfinite(energy).all():
        raise ValueError("energy must be finite and non-negative")
    channels = np.concatenate([energy.sum(axis=1, keepdims=True), energy], axis=1)
    totals = channels.sum(axis=0)
    medians = np.array([np.median(t) for t in totals])  # one per pooled/wavelength channel
    names = ("l1", "angle_diff_deg", "coherence_center", "coherence_surround", "energy_contrast")
    out = {name: [] for name in names}

    for center_sigma, surround_sigma in config.scales_px:
        kc, ks = center_surround_kernels(
            center_sigma, surround_sigma, stride, config.inner_radius_factor)
        center = np.clip(filter_stack(channels, kc, boundary), 0.0, None)
        surround = np.clip(filter_stack(channels, ks, boundary), 0.0, None)
        tc, ts = center.sum(axis=0), surround.sum(axis=0)
        floor = (config.min_energy_fraction * medians)[:, None, None]
        valid = (medians[:, None, None] > 0) & (tc > floor) & (ts > floor)

        zc = doubled_angle_vector(center, thetas_deg, axis=0)
        zs = doubled_angle_vector(surround, thetas_deg, axis=0)
        safe_c, safe_s = np.where(valid, tc, 1.0), np.where(valid, ts, 1.0)
        nan = np.nan
        out["l1"].append(np.where(valid, normalized_l1(center, surround, axis=0), nan))
        out["angle_diff_deg"].append(
            np.where(valid, np.degrees(0.5 * np.abs(np.angle(zc * np.conj(zs)))), nan))
        out["coherence_center"].append(np.where(valid, np.abs(zc) / safe_c, nan))
        out["coherence_surround"].append(np.where(valid, np.abs(zs) / safe_s, nan))
        out["energy_contrast"].append(np.where(valid, np.log(safe_c / safe_s), nan))
    return {name: np.stack(values).astype(np.float32) for name, values in out.items()}


def extract_orientation_contrast_features(
    energy: np.ndarray, thetas_deg: np.ndarray, stride: int,
    config: OrientationContrastConfig, boundary: str = "reflect",
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Return (maps, scalars) for storage.

    l1 and angle_diff_deg keep every wavelength channel when config.per_wavelength
    is True (channel 0 is pooled); the other measures are stored pooled only.
    """
    result = orientation_contrast_maps(energy, thetas_deg, stride, config, boundary)
    keep = slice(None) if config.per_wavelength else slice(0, 1)
    maps = {
        "oc_l1": result["l1"][:, keep],
        "oc_angle_diff_deg": result["angle_diff_deg"][:, keep],
        "oc_coherence_center": result["coherence_center"][:, :1],
        "oc_coherence_surround": result["coherence_surround"][:, :1],
        "oc_energy_contrast": result["energy_contrast"][:, :1],
    }
    pooled_l1 = result["l1"][:, 0]
    scalars = {
        "scales_px": np.asarray(config.scales_px, dtype=np.float64),
        "per_wavelength": np.asarray(config.per_wavelength),
        "global_mean_l1": np.array([
            np.nanmean(m) if np.isfinite(m).any() else np.nan for m in pooled_l1]),
        "valid_fraction": np.array([np.isfinite(m).mean() for m in pooled_l1]),
    }
    return maps, scalars
