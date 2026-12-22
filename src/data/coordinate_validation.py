"""Coordinate validation for fixation data.

Design principles
-----------------
* Nothing is transformed. Declared conventions only change how rows are *checked*.
* ``invalid``    - provably wrong under EVERY interpretation consistent with what is
                   declared (non-finite value, or outside the union of all candidate
                   extents and axis assignments).
* ``valid``      - inside the extent AND every bounds-relevant convention field is
                   resolved AND the image size is known. ``valid`` certifies in-bounds
                   only; it does not certify the vertical orientation (top vs bottom).
* ``unverified`` - passes every applicable check but a claim of validity would need an
                   unresolved convention or an unknown image size.
* ``suspicious`` - looks odd but cannot be called invalid because a convention is
                   unresolved (or only a heuristic screen could be applied).
* Heuristic diagnostics (possible normalization, possible x/y swap) are *hints*, never applied.

Mathematical definition of the valid pixel range
------------------------------------------------
Let S be the image size along an axis (width for the horizontal axis, height for the
vertical axis), b the index base (0 or 1) and tau >= 0 the boundary tolerance in pixels.
Coordinates are treated as *continuous* values. Two reference conventions are supported:

``pixel_center`` - an integer value i names the CENTRE of pixel i. Pixels have indices
    b, ..., b+S-1 and pixel i covers [i - 1/2, i + 1/2]. Image extent:
        [b - 1/2,  b + S - 1/2]
    (b=0: [-0.5, S-0.5]; b=1, the MATLAB convention: [0.5, S+0.5]).
``continuous_edge`` - the coordinate is a continuous position measured from the image edge
    with the first edge at b, so pixel i covers [i, i+1] (b=0, the common graphics
    convention). Image extent:
        [b,  b + S]
    (b=0: [0, S]; b=1 is non-standard but supported: [1, S+1]).

A coordinate v is inside the extent iff   lo - tau <= v <= hi + tau   (inclusive on both
sides). Tolerance is absolute, in pixels, and is applied on both ends.
``origin == "center"`` (pixel units): extent [-S/2, S/2] regardless of base/reference.

If a field is unresolved (``None``), the extent is the UNION (min of lows, max of highs) of
the extents of all interpretations consistent with the declared fields. Consequences:
  * outside the union  -> provably out of range under every interpretation -> ``invalid``;
  * inside the union   -> ``unverified`` (never ``valid``).
If ``xy_swapped`` is unresolved, a row is ``invalid`` only if it is out of range under BOTH
axis assignments; out of range as mapped but inside when exchanged -> ``suspicious``.
Units unresolved: only a generous pixel screen (union over base/reference, corner origin)
is applied and violations are ``suspicious`` only.

Normalized units: extent [0, 1] (+/- ntol) for corner origins; with origin unresolved the
union [-1, 1] is used (so valid is never claimed); a declared centre origin is not checked
because its range ([-0.5, 0.5] vs [-1, 1]) is not defined here.

Known limitations: continuous coordinates at pixel edges cannot be distinguished from
off-by-one errors by bounds checks alone; vertical orientation (top vs bottom) cannot be
verified from numbers; the tolerance is a user choice, not a property of the data.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Mapping, Sequence

import numpy as np
import pandas as pd

VALID_UNITS: tuple[str, ...] = ("pixel", "normalized")
VALID_INDEX_BASES: tuple[int, ...] = (0, 1)
VALID_ORIGINS: tuple[str, ...] = ("top_left", "bottom_left", "center")
VALID_PIXEL_REFERENCES: tuple[str, ...] = ("pixel_center", "continuous_edge")
DEFAULT_SENTINEL_PAIRS: tuple[tuple[float, float], ...] = ((0.0, 0.0), (-1.0, -1.0))

INVALID_REASONS = (
    "missing_coordinate",
    "non_numeric_coordinate",
    "non_finite_coordinate",
    "out_of_image_bounds",
    "out_of_normalized_range",
)
SUSPICIOUS_REASONS = (
    "out_of_bounds_convention_unknown",
    "out_of_bounds_axis_assignment_unresolved",
    "sentinel_pair",
)


class CoordinateValidationError(ValueError):
    """Input to coordinate validation is unusable (not a data-quality finding)."""


@dataclass(frozen=True)
class CoordinateConvention:
    """Declared coordinate convention; ``None`` means unresolved.

    ``pixel_reference`` (new, appended last to keep positional compatibility) selects
    pixel-centre vs continuous-edge semantics for pixel units.
    """

    units: str | None = None
    index_base: int | None = None
    origin: str | None = None
    xy_swapped: bool | None = None
    pixel_reference: str | None = None

    def __post_init__(self) -> None:
        if self.units is not None and self.units not in VALID_UNITS:
            raise ValueError(f"units must be one of {VALID_UNITS} or None, got {self.units!r}")
        if self.index_base is not None and (isinstance(self.index_base, bool) or self.index_base not in VALID_INDEX_BASES):
            raise ValueError(f"index_base must be one of {VALID_INDEX_BASES} or None, got {self.index_base!r}")
        if self.origin is not None and self.origin not in VALID_ORIGINS:
            raise ValueError(f"origin must be one of {VALID_ORIGINS} or None, got {self.origin!r}")
        if self.xy_swapped is not None and not isinstance(self.xy_swapped, bool):
            raise ValueError(f"xy_swapped must be a bool or None, got {self.xy_swapped!r}")
        if self.pixel_reference is not None and self.pixel_reference not in VALID_PIXEL_REFERENCES:
            raise ValueError(f"pixel_reference must be one of {VALID_PIXEL_REFERENCES} or None, got {self.pixel_reference!r}")

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any] | None) -> "CoordinateConvention":
        m = mapping or {}
        return cls(
            units=m.get("units"),
            index_base=m.get("index_base"),
            origin=m.get("origin"),
            xy_swapped=m.get("xy_swapped"),
            pixel_reference=m.get("pixel_reference"),
        )

    def unresolved_fields(self) -> list[str]:
        """Unresolved fields that are relevant for the declared units/origin."""
        names = [n for n, v in asdict(self).items() if v is None]
        if self.units == "normalized" or self.origin == "center":
            names = [n for n in names if n not in ("index_base", "pixel_reference")]
        return names


@dataclass
class CoordinateValidationResult:
    """Output of :func:`validate_coordinates`.

    ``row_flags`` has the input's index and columns ``status`` and ``reasons``
    (``;``-joined reason codes). ``status`` is one of valid / unverified /
    suspicious / invalid.
    """

    row_flags: pd.DataFrame
    summary: dict[str, Any]
    hints: list[str]
    unresolved: list[str]
    convention: CoordinateConvention


@dataclass
class DimensionJoinReport:
    """Explicit accounting of an image-dimension lookup (see :func:`attach_image_dimensions`)."""

    conflict_policy: str
    n_fixation_rows: int
    n_fixation_rows_missing_id: int
    n_fixation_rows_id_not_in_metadata: int
    n_unmatched_unique_ids: int
    unmatched_id_examples: list[str]
    n_fixation_rows_metadata_unusable: int
    n_metadata_rows: int
    n_metadata_rows_missing_id: int
    n_metadata_exact_duplicate_rows: int
    n_metadata_ids: int
    n_ids_with_conflicting_dimensions: int
    conflicting_id_examples: list[str]
    n_metadata_ids_with_invalid_dimensions: int
    n_metadata_ids_without_fixations: int
    notes: list[str] = field(default_factory=list)


_UNRESOLVED_TEXT = {
    "units": "Coordinate units (pixel vs normalized) are not declared.",
    "index_base": "Index base (0- vs 1-indexed) is not declared.",
    "origin": "Origin is not declared; it cannot be verified from coordinate values alone "
    "(confirm from documentation or by overlaying fixations on images).",
    "xy_swapped": "Whether fixation_x/fixation_y are swapped is not declared.",
    "pixel_reference": "Pixel reference (pixel_center vs continuous_edge) is not declared; "
    "the two differ by half a pixel at each border.",
}


# --------------------------------------------------------------------------- #
# Extent definitions
# --------------------------------------------------------------------------- #
def pixel_extent_candidates(
    index_base: int | None, reference: str | None, origin: str | None
) -> list[tuple[str, int | None, str | None]]:
    """All (origin_kind, base, reference) interpretations consistent with the declared fields."""
    if origin == "center":
        return [("center", None, None)]
    kinds = ["corner"] if origin in ("top_left", "bottom_left") else ["corner", "center"]
    out: list[tuple[str, int | None, str | None]] = []
    for kind in kinds:
        if kind == "center":
            out.append(("center", None, None))
            continue
        for b in (index_base,) if index_base is not None else VALID_INDEX_BASES:
            for r in (reference,) if reference is not None else VALID_PIXEL_REFERENCES:
                out.append(("corner", int(b), r))
    return out


def pixel_extent_bounds(
    size: Any, candidates: Sequence[tuple[str, int | None, str | None]], tol: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    """Inclusive ``(lo, hi)`` arrays: union over ``candidates`` of the image extent, widened by ``tol``.

    pixel_center: [b - 1/2, b + S - 1/2]; continuous_edge: [b, b + S]; centre origin: [-S/2, S/2].
    NaN sizes give NaN bounds (comparisons are then False, i.e. 'not checkable').
    """
    s = np.asarray(size, dtype=float)
    los, his = [], []
    for kind, b, ref in candidates:
        if kind == "center":
            lo, hi = -s / 2.0, s / 2.0
        elif ref == "pixel_center":
            lo, hi = b - 0.5 + 0.0 * s, b - 0.5 + s
        else:  # continuous_edge
            lo, hi = b + 0.0 * s, b + s
        los.append(lo)
        his.append(hi)
    return np.min(los, axis=0) - tol, np.max(his, axis=0) + tol


def _describe_candidates(cands: Sequence[tuple[str, int | None, str | None]]) -> list[str]:
    return [c[0] if c[0] == "center" else f"corner/base{c[1]}/{c[2]}" for c in cands]


def _is_nested(value: Any) -> bool:
    return isinstance(value, (list, tuple, set, dict, np.ndarray))


def _as_numeric(values: Any, name: str) -> tuple[pd.Series, pd.Series]:
    s = values if isinstance(values, pd.Series) else pd.Series(values)
    if s.dtype == object and s.map(_is_nested).any():
        raise CoordinateValidationError(
            f"'{name}' contains list-like cells. Expand them explicitly first "
            "(see src.data.dataset_loader.explode_list_columns)."
        )
    return s, pd.to_numeric(s, errors="coerce")


def _size_array(size: Any, n: int, name: str) -> np.ndarray:
    """Positional per-row size array; non-positive or missing sizes become NaN."""
    if size is None:
        return np.full(n, np.nan)
    if np.isscalar(size):
        arr = np.full(n, float(size))
    else:
        arr = pd.to_numeric(pd.Series(size), errors="coerce").to_numpy(dtype=float, na_value=np.nan)
        if arr.shape[0] != n:
            raise CoordinateValidationError(f"{name} has length {arr.shape[0]} but coordinates have length {n}")
    return np.where(np.isfinite(arr) & (arr > 0), arr, np.nan)


# --------------------------------------------------------------------------- #
# Image-dimension lookup
# --------------------------------------------------------------------------- #
def _id_kind(s: pd.Series) -> str:
    kind = pd.api.types.infer_dtype(s, skipna=True)
    return "numeric" if kind in ("integer", "floating", "mixed-integer-float") else kind


def _check_id_compatibility(a: pd.Series, b: pd.Series) -> None:
    ka, kb = _id_kind(a), _id_kind(b)
    if "empty" in (ka, kb):
        return
    if ka != kb or ka in ("categorical", "mixed", "mixed-integer"):
        raise CoordinateValidationError(
            f"Image id types are incompatible or ambiguous ({a.dtype}/{ka} vs {b.dtype}/{kb}); "
            "ids are never coerced automatically. Convert explicitly before calling."
        )


def attach_image_dimensions(
    fixation_image_ids: pd.Series,
    image_meta: pd.DataFrame,
    *,
    meta_image_col: str,
    width_col: str,
    height_col: str,
    on_conflict: Literal["raise", "exclude"] = "raise",
    return_report: bool = False,
    max_examples: int = 20,
) -> tuple[pd.Series, pd.Series] | tuple[pd.Series, pd.Series, DimensionJoinReport]:
    """Look up per-row image width/height by image id (a key lookup, never a positional join).

    Handling of metadata:
      * rows without an id are ignored (counted);
      * dimensions that are non-numeric, non-finite or <= 0 carry no information (the row is
        ignored; an id with no usable row yields NaN and is counted);
      * exact duplicate (id, width, height) rows are collapsed consistently (counted), numeric
        value equality is used (100 == 100.0);
      * an id with several DIFFERENT usable dimension pairs is a conflict: ``on_conflict="raise"``
        raises :class:`CoordinateValidationError` naming the ids; ``"exclude"`` yields NaN for
        that id and reports it.
    Fixation ids absent from the metadata yield NaN and are counted/listed separately from ids
    whose metadata is unusable. Id types are never coerced: incompatible types raise.
    Returned Series share ``fixation_image_ids.index``. With ``return_report=True`` a
    :class:`DimensionJoinReport` is returned as a third element.
    """
    if on_conflict not in ("raise", "exclude"):
        raise CoordinateValidationError("on_conflict must be 'raise' or 'exclude'")
    for col in (meta_image_col, width_col, height_col):
        if col not in image_meta.columns:
            raise CoordinateValidationError(f"Column {col!r} not found in image metadata")
    ids = fixation_image_ids
    _check_id_compatibility(ids, image_meta[meta_image_col])

    n_meta_rows = len(image_meta)
    meta = pd.DataFrame(
        {
            "_id": image_meta[meta_image_col].to_numpy(),
            "_w": pd.to_numeric(image_meta[width_col], errors="coerce").to_numpy(dtype=float, na_value=np.nan),
            "_h": pd.to_numeric(image_meta[height_col], errors="coerce").to_numpy(dtype=float, na_value=np.nan),
        }
    )
    has_id = meta["_id"].notna()
    n_meta_missing_id = int((~has_id).sum())
    meta = meta[has_id]
    all_meta_ids = set(meta["_id"])
    usable = meta[np.isfinite(meta["_w"]) & np.isfinite(meta["_h"]) & (meta["_w"] > 0) & (meta["_h"] > 0)]
    n_invalid_ids = len(all_meta_ids - set(usable["_id"]))
    deduped = usable.drop_duplicates()
    n_exact_dups = int(len(usable) - len(deduped))
    conflict_mask = deduped["_id"].duplicated(keep=False)
    conflict_ids = list(pd.unique(deduped.loc[conflict_mask, "_id"]))
    conflict_examples = [str(v) for v in conflict_ids[:max_examples]]
    if conflict_ids and on_conflict == "raise":
        raise CoordinateValidationError(
            f"{len(conflict_ids)} image id(s) have conflicting dimensions in the image metadata "
            f"(examples: {conflict_examples}); resolve them or use on_conflict='exclude'"
        )
    clean = deduped[~conflict_mask]
    lookup_w = dict(zip(clean["_id"], clean["_w"]))
    lookup_h = dict(zip(clean["_id"], clean["_h"]))
    widths = pd.to_numeric(ids.map(lookup_w), errors="coerce")
    heights = pd.to_numeric(ids.map(lookup_h), errors="coerce")

    missing_id = ids.isna()
    in_meta = ids.isin(all_meta_ids)
    usable_ids = ids.isin(set(clean["_id"]))
    not_in_meta = ~missing_id & ~in_meta
    unusable = in_meta & ~usable_ids
    unmatched_unique = ids[not_in_meta].drop_duplicates()
    report = DimensionJoinReport(
        conflict_policy=on_conflict,
        n_fixation_rows=int(len(ids)),
        n_fixation_rows_missing_id=int(missing_id.sum()),
        n_fixation_rows_id_not_in_metadata=int(not_in_meta.sum()),
        n_unmatched_unique_ids=int(len(unmatched_unique)),
        unmatched_id_examples=[str(v) for v in unmatched_unique.head(max_examples)],
        n_fixation_rows_metadata_unusable=int(unusable.sum()),
        n_metadata_rows=int(n_meta_rows),
        n_metadata_rows_missing_id=n_meta_missing_id,
        n_metadata_exact_duplicate_rows=n_exact_dups,
        n_metadata_ids=int(len(all_meta_ids)),
        n_ids_with_conflicting_dimensions=int(len(conflict_ids)),
        conflicting_id_examples=conflict_examples,
        n_metadata_ids_with_invalid_dimensions=int(n_invalid_ids),
        n_metadata_ids_without_fixations=int(len(all_meta_ids - set(ids.dropna()))),
    )
    if return_report:
        return widths, heights, report
    return widths, heights


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #
def validate_coordinates(
    x: Any,
    y: Any,
    *,
    width: Any = None,
    height: Any = None,
    convention: CoordinateConvention | None = None,
    boundary_tolerance_px: float = 1.0,
    normalized_tolerance: float = 1e-6,
    sentinel_pairs: Sequence[tuple[float, float]] = DEFAULT_SENTINEL_PAIRS,
) -> CoordinateValidationResult:
    """Validate fixation coordinates row by row (see the module docstring for the mathematics).

    ``width``/``height`` may be ``None``, a scalar, or a sequence aligned by *position* with
    ``x``/``y``. If ``convention.xy_swapped`` is True the supplied ``x`` is interpreted as the
    vertical axis *for checking only*.
    """
    convention = convention or CoordinateConvention()
    tol, ntol = float(boundary_tolerance_px), float(normalized_tolerance)
    if tol < 0 or ntol < 0:
        raise CoordinateValidationError("Tolerances must be non-negative")

    xs, xn = _as_numeric(x, "x")
    ys, yn = _as_numeric(y, "y")
    n = len(xs)
    if len(ys) != n:
        raise CoordinateValidationError(f"x and y differ in length ({n} vs {len(ys)})")
    index = xs.index if isinstance(x, pd.Series) else pd.RangeIndex(n)

    xv = xn.to_numpy(dtype=float, na_value=np.nan)
    yv = yn.to_numpy(dtype=float, na_value=np.nan)
    missing = xs.isna().to_numpy() | ys.isna().to_numpy()
    non_numeric = (~missing) & (np.isnan(xv) | np.isnan(yv))
    non_finite = np.isinf(xv) | np.isinf(yv)
    finite = np.isfinite(xv) & np.isfinite(yv)

    wa = _size_array(width, n, "width")
    ha = _size_array(height, n, "height")
    sizes_known = np.isfinite(wa) & np.isfinite(ha)
    known = finite & sizes_known

    swapped = convention.xy_swapped
    if swapped is True:
        assignments = [(yv, xv)]
    elif swapped is False:
        assignments = [(xv, yv)]
    else:
        assignments = [(xv, yv), (yv, xv)]

    checked = np.zeros(n, dtype=bool)
    oob_pixel = np.zeros(n, dtype=bool)
    oob_norm = np.zeros(n, dtype=bool)
    oob_unknown = np.zeros(n, dtype=bool)
    axis_ambiguous = np.zeros(n, dtype=bool)
    bounds_resolved = False
    cand_desc: list[str] = []

    def _outside(hv: np.ndarray, vv: np.ndarray, lo_h, hi_h, lo_v, hi_v) -> np.ndarray:
        return (hv < lo_h) | (hv > hi_h) | (vv < lo_v) | (vv > hi_v)

    with np.errstate(invalid="ignore"):
        if convention.units == "pixel":
            cands = pixel_extent_candidates(convention.index_base, convention.pixel_reference, convention.origin)
            cand_desc = _describe_candidates(cands)
            lo_h, hi_h = pixel_extent_bounds(wa, cands, tol)
            lo_v, hi_v = pixel_extent_bounds(ha, cands, tol)
            outs = [_outside(h, v, lo_h, hi_h, lo_v, hi_v) for h, v in assignments]
            outside_all = np.logical_and.reduce(outs)
            oob_pixel = known & outside_all
            if swapped is None:
                axis_ambiguous = known & outs[0] & ~outside_all
            bounds_resolved = len(cands) == 1 and swapped is not None
            if bounds_resolved:
                checked = known & ~outside_all
            mode = "pixel/" + ("resolved: " if bounds_resolved else "union of: ") + ", ".join(cand_desc)
        elif convention.units == "normalized":
            if convention.origin == "center":
                mode = "normalized/center-origin (range undefined; not checked)"
            else:
                lo, hi = (0.0, 1.0) if convention.origin in ("top_left", "bottom_left") else (-1.0, 1.0)
                outside = (xv < lo - ntol) | (xv > hi + ntol) | (yv < lo - ntol) | (yv > hi + ntol)
                oob_norm = finite & outside
                bounds_resolved = convention.origin in ("top_left", "bottom_left")
                if bounds_resolved:
                    checked = finite & ~outside
                mode = f"normalized/[{lo:g},{hi:g}]" + ("" if bounds_resolved else " (origin unresolved: union)")
        else:
            screen_origin = convention.origin if convention.origin is not None else "top_left"  # screen only
            cands = pixel_extent_candidates(convention.index_base, convention.pixel_reference, screen_origin)
            cand_desc = _describe_candidates(cands)
            lo_h, hi_h = pixel_extent_bounds(wa, cands, tol)
            lo_v, hi_v = pixel_extent_bounds(ha, cands, tol)
            oob_unknown = known & _outside(assignments[0][0], assignments[0][1], lo_h, hi_h, lo_v, hi_v)
            mode = "units-unknown (generous pixel screen; suspicious flags only)"

    sentinel = np.zeros(n, dtype=bool)
    for sx, sy in sentinel_pairs:
        sentinel |= finite & (xv == sx) & (yv == sy)

    reason_masks = [
        ("missing_coordinate", "invalid", missing),
        ("non_numeric_coordinate", "invalid", non_numeric),
        ("non_finite_coordinate", "invalid", non_finite),
        ("out_of_image_bounds", "invalid", oob_pixel),
        ("out_of_normalized_range", "invalid", oob_norm),
        ("out_of_bounds_convention_unknown", "suspicious", oob_unknown),
        ("out_of_bounds_axis_assignment_unresolved", "suspicious", axis_ambiguous),
        ("sentinel_pair", "suspicious", sentinel),
    ]
    reasons = np.full(n, "", dtype=object)
    invalid = np.zeros(n, dtype=bool)
    suspicious = np.zeros(n, dtype=bool)
    reason_counts: dict[str, dict[str, Any]] = {}
    for code, severity, mask in reason_masks:
        count = int(mask.sum())
        if count == 0:
            continue
        reason_counts[code] = {"severity": severity, "n_rows": count}
        sub = reasons[mask]
        reasons[mask] = np.where(sub == "", code, np.char.add(sub.astype(str), ";" + code))
        if severity == "invalid":
            invalid |= mask
        else:
            suspicious |= mask

    status = np.full(n, "unverified", dtype=object)
    status[checked] = "valid"
    status[suspicious] = "suspicious"
    status[invalid] = "invalid"

    # ---- hints -------------------------------------------------------------- #
    hints: list[str] = []
    swap_diag: dict[str, Any] | None = None
    with np.errstate(invalid="ignore"):
        scr = pixel_extent_candidates(None, None, "top_left")
        slo_h, shi_h = pixel_extent_bounds(wa, scr, tol)
        slo_v, shi_v = pixel_extent_bounds(ha, scr, tol)
        m = known & (wa != ha)
        if convention.units != "normalized" and m.any():
            asis = ~_outside(xv, yv, slo_h, shi_h, slo_v, shi_v)
            exch = ~_outside(yv, xv, slo_h, shi_h, slo_v, shi_v)
            f_asis, f_exch = float(asis[m].mean()), float(exch[m].mean())
            swap_diag = {
                "n_rows_evaluated": int(m.sum()),
                "fraction_in_range_as_mapped": f_asis,
                "fraction_in_range_if_axes_exchanged": f_exch,
            }
            if convention.xy_swapped is None and f_exch > f_asis:
                hints.append(
                    f"HINT (not applied): {f_exch:.1%} of rows fall inside the image if x and y are exchanged vs "
                    f"{f_asis:.1%} as mapped; fixation_x/fixation_y may be swapped. Confirm with documentation."
                )
    if convention.units is None and finite.any():
        vmin = float(min(xv[finite].min(), yv[finite].min()))
        vmax = float(max(xv[finite].max(), yv[finite].max()))
        if vmin >= 0 and vmax <= 1:
            hints.append(
                "HINT (not applied): all finite coordinates lie in [0, 1], consistent with normalized coordinates. "
                "Confirm with documentation."
            )
        elif vmax > 1 and sizes_known.any():
            hints.append("HINT: coordinates exceed 1, so they are not consistent with [0, 1] normalized coordinates.")

    unresolved = [_UNRESOLVED_TEXT[f] for f in convention.unresolved_fields()]
    if convention.units != "normalized" and not sizes_known.any():
        unresolved.append("No valid image dimensions available; pixel bounds could not be checked.")
    if convention.units is not None and not bounds_resolved:
        unresolved.append(
            "Bounds-relevant conventions are not fully resolved: in-range rows are reported 'unverified', "
            "never 'valid'; 'invalid' is claimed only outside the union of all consistent interpretations."
        )

    flags = pd.DataFrame({"status": status, "reasons": reasons}, index=index)
    summary = {
        "n_rows": n,
        "status_counts": {s: int((status == s).sum()) for s in ("valid", "unverified", "suspicious", "invalid")},
        "reason_counts": reason_counts,
        "bounds_mode": mode,
        "bounds_resolved": bounds_resolved,
        "bounds_candidates": cand_desc,
        "n_rows_bounds_checked": int(checked.sum()),
        "n_rows_without_valid_image_size": int((~sizes_known).sum()),
        "axes_swapped_for_checks": swapped is True,
        "boundary_tolerance_px": tol,
        "normalized_tolerance": ntol,
        "swap_diagnostic": swap_diag,
        "convention": asdict(convention),
    }
    return CoordinateValidationResult(flags, summary, hints, unresolved, convention)


def validate_dataframe_coordinates(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    *,
    width_col: str | None = None,
    height_col: str | None = None,
    image_size: tuple[float, float] | None = None,
    **kwargs: Any,
) -> CoordinateValidationResult:
    """Convenience wrapper: validate ``df[x_col]``/``df[y_col]``.

    Image size comes from ``width_col``/``height_col`` or a single
    ``image_size=(width, height)``; giving both is an error (no silent choice).
    """
    for col in (x_col, y_col, width_col, height_col):
        if col is not None and col not in df.columns:
            raise CoordinateValidationError(f"Column {col!r} not found in DataFrame")
    if image_size is not None and (width_col is not None or height_col is not None):
        raise CoordinateValidationError("Give either image_size or width_col/height_col, not both")
    if (width_col is None) != (height_col is None):
        raise CoordinateValidationError("width_col and height_col must be given together")
    width = height = None
    if image_size is not None:
        width, height = image_size
    elif width_col is not None and height_col is not None:
        width, height = df[width_col], df[height_col]
    return validate_coordinates(df[x_col], df[y_col], width=width, height=height, **kwargs)
