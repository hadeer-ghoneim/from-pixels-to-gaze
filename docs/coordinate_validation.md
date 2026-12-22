# Coordinate validation: mathematical boundary definitions

Implemented in `src/data/coordinate_validation.py`. Nothing is ever transformed; declared
conventions only change how rows are *checked*. All statements below are definitions of the
checks, not facts about COCO-FreeView (whose actual conventions must be confirmed from its
documentation and from overlays of fixations on images).

## 1. Terms
| term | meaning |
|---|---|
| S | image size along an axis: width for the horizontal axis, height for the vertical axis |
| b | index base: 0 (first pixel has index 0) or 1 |
| tau | boundary tolerance in pixels, `boundary_tolerance_px` (>= 0, absolute, both ends) |
| `pixel_center` | an integer value i names the **centre** of pixel i; pixel i covers [i-1/2, i+1/2] |
| `continuous_edge` | the value is a continuous position measured from the image edge; pixel i covers [i, i+1] (b = 0) |

`pixel_reference` is a separate configuration field from `index_base`: base says what number
the first pixel gets, reference says whether a number names a pixel centre or a position.

## 2. Image extent [lo, hi] per supported convention (before tolerance)
| index base | `pixel_center` | `continuous_edge` |
|---|---|---|
| 0 | [-1/2, S - 1/2] | [0, S] |
| 1 | [1/2, S + 1/2] (MATLAB-style) | [1, S + 1] (non-standard; supported for completeness) |

Origin `center` (pixel units): [-S/2, S/2] irrespective of base and reference.
`top_left` and `bottom_left` have identical extents; orientation cannot be verified from bounds.

A value v is **inside** iff `lo - tau <= v <= hi + tau` (both ends inclusive).
Example (S = 100, tau = 0): continuous_edge/0 -> [0, 100]; pixel_center/0 -> [-0.5, 99.5];
continuous_edge/1 -> [1, 101]; pixel_center/1 -> [0.5, 100.5].

Correction made in this revision: the earlier implementation used `[b - tau, b + S + tau]` for
every reference, which is only correct for `continuous_edge`; for pixel centres it overshot by
half a pixel and, for b = 1, silently meant "continuous edges starting at 1". The reference is now
explicit and never inferred.

## 3. Unresolved fields: union of interpretations
If `index_base`, `pixel_reference` or `origin` is `null`, the extent is the **union** (min of
lows, max of highs) over all interpretations consistent with the declared fields (an
unresolved origin adds the centre extent). With S = 100, tau = 0:

| declared | extent used |
|---|---|
| base 0, reference unresolved | [-0.5, 100] |
| reference continuous_edge, base unresolved | [0, 101] |
| both unresolved | [-0.5, 101] |

If `xy_swapped` is `null`, both axis assignments are tried.

## 4. Status semantics
| status | rule |
|---|---|
| `invalid` | non-numeric/missing/non-finite value; or **outside the extent under every consistent interpretation** (union, and both axis assignments if unresolved) |
| `valid` | inside the extent, every bounds-relevant field resolved (units, base and reference for corner origins, origin, `xy_swapped`) and image size known |
| `unverified` | no violation found, but validity cannot be claimed: unresolved field(s) or unknown/invalid image size |
| `suspicious` | out of range only under the generous screen used when units are unknown; out of range as mapped but inside if axes are exchanged (`xy_swapped` unresolved); or a sentinel pair such as (0, 0) / (-1, -1) |

With units unresolved nothing is ever `invalid` for being out of range (only non-numeric values are).
`valid` means "in bounds"; it does not certify vertical orientation or that coordinates are
semantically correct.

Normalized units: extent [0, 1] (+/- `normalized_tolerance`) for top/bottom-left origins; with an
unresolved origin the union [-1, 1] is used and `valid` is not claimed; a declared centre origin is
not checked (its range is not defined here).

## 5. Image-dimension lookup (`attach_image_dimensions`)
* Key lookup by image id, never by row position; the result keeps the fixation index.
* Rows without id, and rows whose width/height are non-numeric, non-finite or <= 0, carry no information.
* Exact duplicate (id, width, height) rows are collapsed (numeric equality: 100 == 100.0) and counted.
* An id with **different** usable dimension pairs is a conflict: raised by default, or
  `on_conflict="exclude"` (NaN for that id) - always reported with example ids.
* Fixation ids absent from the metadata, missing ids, ids with unusable metadata and metadata ids never
  used are counted separately in `DimensionJoinReport` (`return_report=True`); the inspection report
  includes it as `coordinates.dimension_join`.
* Id types are never coerced: str vs numeric, mixed or categorical ids raise (int vs float ids are accepted).

## 6. Limitations
* Bounds checks cannot detect off-by-one errors or a wrong origin; they catch only gross violations.
* A coordinate between `S - 1/2` and `S` is legal under `continuous_edge` but outside `pixel_center`;
  only documentation can say which applies.
* Tolerance is an analyst's choice (default 1 px), not a data property.
* Sentinel pairs and the swap/normalization hints are heuristics and are never applied.
* None of this has been executed; the tests are written but have not been run.
