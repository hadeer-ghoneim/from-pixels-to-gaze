"""Computational color-opponent features and local color contrast.

These are computationally inspired opponent representations of the *original* RGB
image. They are not a model of retinal, LGN or V1 color processing: the display
primaries, calibration and viewing conditions of the experiment are unknown, so all
signals below are uncalibrated approximations.

Color spaces (``ColorConfig.space``)
------------------------------------
Both start from sRGB values in [0, 1] and linearize them with the sRGB transfer
function (the same function as ``image_preprocessing.srgb_to_linear``).

``cone_opponent`` (default)
    XYZ = M_sRGB->XYZ @ linear RGB (D65 primaries).
    LMS = M_HPE @ XYZ, with a Hunt-Pointer-Estevez-type matrix (D65-normalized,
    as tabulated in Fairchild, Color Appearance Models, 3rd ed.). Each cone signal
    is divided by its response to the display white (1, 1, 1), so every achromatic
    pixel gives L = M = S and therefore zero opponency.
    red_green   = L - M              (positive: reddish, negative: greenish)
    blue_yellow = S - (L + M) / 2    (positive: bluish, negative: yellowish)
    The signals are not divided by luminance (this is not a MacLeod-Boynton
    chromaticity); brighter colors give larger magnitudes.

``lab``
    CIELAB under D65. red_green = a* / 100; blue_yellow = -b* / 100, so that a
    positive blue_yellow again means bluish.

Derived quantities
------------------
chroma = sqrt(red_green^2 + blue_yellow^2).
local color contrast at sigma: the Gaussian-weighted local standard deviation of
each opponent channel (same definition as the luminance ``local_std``), and
color_contrast = sqrt(sd_rg^2 + sd_by^2), the total local chromatic variability.

Gray input gives exactly zero opponency by construction. Maps are block-averaged
by ``ColorConfig.stride`` after the full-resolution computation; the stored
arrays keep the original image coordinates (see ``feature_maps``).
"""
from __future__ import annotations

import numpy as np

from .contrast_features import local_std
from .feature_config import ColorConfig
from .image_preprocessing import block_mean, srgb_to_linear

COLOR_MAP_NAMES = (
    "color_rg", "color_by", "color_chroma",
    "color_contrast_rg", "color_contrast_by", "color_contrast",
)

_SRGB_TO_XYZ = np.array([
    [0.4124564, 0.3575761, 0.1804375],
    [0.2126729, 0.7151522, 0.0721750],
    [0.0193339, 0.1191920, 0.9503041],
])
_XYZ_TO_LMS = np.array([
    [0.38971, 0.68898, -0.07868],
    [-0.22981, 1.18340, 0.04641],
    [0.0, 0.0, 1.0],
])
_D65_WHITE = np.array([0.95047, 1.0, 1.08883])


def _white_normalized_cone_matrix() -> np.ndarray:
    matrix = _XYZ_TO_LMS @ _SRGB_TO_XYZ
    return matrix / (matrix @ np.ones(3))[:, None]


_CONE_MATRIX = _white_normalized_cone_matrix()


def _lab_f(t: np.ndarray) -> np.ndarray:
    delta = 6.0 / 29.0
    return np.where(t > delta ** 3, np.cbrt(t), t / (3 * delta ** 2) + 4.0 / 29.0)


def rgb_to_opponent(rgb: np.ndarray, space: str = "cone_opponent") -> tuple[np.ndarray, np.ndarray]:
    """Return (red_green, blue_yellow) float32 maps of shape (H, W) from an RGB image.

    rgb: (H, W, 3), sRGB-encoded values in [0, 1].
    """
    rgb = np.asarray(rgb, dtype=np.float32)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"rgb must have shape (H, W, 3), got {rgb.shape}")
    linear = srgb_to_linear(np.clip(rgb, 0.0, 1.0)).astype(np.float64)
    if space == "cone_opponent":
        lms = linear @ _CONE_MATRIX.T
        l_cone, m_cone, s_cone = lms[..., 0], lms[..., 1], lms[..., 2]
        return (l_cone - m_cone).astype(np.float32), (s_cone - 0.5 * (l_cone + m_cone)).astype(np.float32)
    if space == "lab":
        f = _lab_f((linear @ _SRGB_TO_XYZ.T) / _D65_WHITE)
        a_star = 500.0 * (f[..., 0] - f[..., 1])
        b_star = 200.0 * (f[..., 1] - f[..., 2])
        return (a_star / 100.0).astype(np.float32), (-b_star / 100.0).astype(np.float32)
    raise ValueError(f"Unknown color space {space!r}")


def color_fullres(
    rgb: np.ndarray, config: ColorConfig, boundary: str = "reflect"
) -> dict[str, np.ndarray]:
    """Full-resolution color maps: 2D arrays for the opponent channels and chroma,
    (n_sigmas, H, W) stacks for the local color contrasts."""
    red_green, blue_yellow = rgb_to_opponent(rgb, config.space)
    contrast_rg = np.stack([local_std(red_green, s, boundary) for s in config.contrast_sigmas])
    contrast_by = np.stack([local_std(blue_yellow, s, boundary) for s in config.contrast_sigmas])
    return {
        "color_rg": red_green,
        "color_by": blue_yellow,
        "color_chroma": np.hypot(red_green, blue_yellow).astype(np.float32),
        "color_contrast_rg": contrast_rg,
        "color_contrast_by": contrast_by,
        "color_contrast": np.sqrt(contrast_rg ** 2 + contrast_by ** 2).astype(np.float32),
    }


def extract_color_features(
    rgb: np.ndarray, config: ColorConfig, boundary: str = "reflect"
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Return (maps, scalars); maps are block-averaged by config.stride."""
    full = color_fullres(rgb, config, boundary)
    pixels = np.asarray(rgb)
    is_gray = bool(np.all(pixels[..., 0] == pixels[..., 1]) and np.all(pixels[..., 1] == pixels[..., 2]))
    n_sigmas = len(config.contrast_sigmas)
    scalars = {
        "global_mean_rg": np.asarray(full["color_rg"].mean(dtype=np.float64)),
        "global_std_rg": np.asarray(full["color_rg"].std(dtype=np.float64)),
        "global_mean_by": np.asarray(full["color_by"].mean(dtype=np.float64)),
        "global_std_by": np.asarray(full["color_by"].std(dtype=np.float64)),
        "global_mean_chroma": np.asarray(full["color_chroma"].mean(dtype=np.float64)),
        "global_mean_color_contrast": full["color_contrast"].reshape(n_sigmas, -1).mean(
            axis=1, dtype=np.float64),
        "achromatic_fraction": np.asarray(
            float((full["color_chroma"] < config.achromatic_threshold).mean())),
        "sigmas": np.asarray(config.contrast_sigmas, dtype=np.float64),
        "is_gray": np.asarray(is_gray),
        "space": np.asarray(config.space),
    }
    return {name: block_mean(full[name], config.stride) for name in COLOR_MAP_NAMES}, scalars
