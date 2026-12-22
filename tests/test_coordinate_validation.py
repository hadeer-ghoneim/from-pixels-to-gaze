"""Tests for src.data.coordinate_validation (synthetic data only; written, not executed).

Image used unless stated: width W=100, height H=50. Exact-boundary tests use tolerance 0.
"""
import numpy as np
import pandas as pd
import pytest

from src.data.coordinate_validation import (
    CoordinateConvention,
    CoordinateValidationError,
    attach_image_dimensions,
    pixel_extent_bounds,
    pixel_extent_candidates,
    validate_coordinates,
    validate_dataframe_coordinates,
)


def conv(base=0, ref="continuous_edge", origin="top_left", swapped=False, units="pixel"):
    return CoordinateConvention(units=units, index_base=base, origin=origin, xy_swapped=swapped, pixel_reference=ref)


EDGE0, CENTER0 = conv(0, "continuous_edge"), conv(0, "pixel_center")
EDGE1, CENTER1 = conv(1, "continuous_edge"), conv(1, "pixel_center")
PIXEL0 = EDGE0  # historical name: zero-based, continuous edge


def statuses(result):
    return result.row_flags["status"].tolist()


def run_x(xs, convention, tol=0.0, y=10.0, w=100, h=50):
    """Validate horizontal values xs with a fixed in-range y."""
    xs = list(xs)
    return statuses(
        validate_coordinates(pd.Series(xs), pd.Series([y] * len(xs)), width=w, height=h, convention=convention, boundary_tolerance_px=tol)
    )


def run_y(ys, convention, tol=0.0, x=10.0, w=100, h=50):
    ys = list(ys)
    return statuses(
        validate_coordinates(pd.Series([x] * len(ys)), pd.Series(ys), width=w, height=h, convention=convention, boundary_tolerance_px=tol)
    )


# ---- extent mathematics ------------------------------------------------------ #
@pytest.mark.parametrize(
    "base,ref,lo,hi",
    [(0, "continuous_edge", 0.0, 100.0), (1, "continuous_edge", 1.0, 101.0), (0, "pixel_center", -0.5, 99.5), (1, "pixel_center", 0.5, 100.5)],
)
def test_pixel_extent_formulas(base, ref, lo, hi):
    cands = pixel_extent_candidates(base, ref, "top_left")
    assert len(cands) == 1
    l, h = pixel_extent_bounds(100.0, cands, tol=0.0)
    assert (float(l), float(h)) == (lo, hi)
    l2, h2 = pixel_extent_bounds(100.0, cands, tol=1.5)
    assert (float(l2), float(h2)) == (lo - 1.5, hi + 1.5)


def test_center_origin_extent_and_union_of_unresolved():
    l, h = pixel_extent_bounds(100.0, pixel_extent_candidates(None, None, "center"))
    assert (float(l), float(h)) == (-50.0, 50.0)
    l, h = pixel_extent_bounds(100.0, pixel_extent_candidates(0, None, "top_left"))  # reference unresolved
    assert (float(l), float(h)) == (-0.5, 100.0)
    l, h = pixel_extent_bounds(100.0, pixel_extent_candidates(None, "continuous_edge", "top_left"))  # base unresolved
    assert (float(l), float(h)) == (0.0, 101.0)
    l, h = pixel_extent_bounds(100.0, pixel_extent_candidates(None, None, "top_left"))
    assert (float(l), float(h)) == (-0.5, 101.0)


# ---- exact boundaries per convention (tolerance 0) ----------------------------- #
def test_exact_boundaries_edge0():
    assert run_x([0.0, 100.0], EDGE0) == ["valid", "valid"]
    assert run_x([-0.0001, 100.0001], EDGE0) == ["invalid", "invalid"]
    assert run_y([0.0, 50.0], EDGE0) == ["valid", "valid"]
    assert run_y([-0.0001, 50.0001], EDGE0) == ["invalid", "invalid"]


def test_exact_boundaries_center0_differs_from_edge0():
    assert run_x([-0.5, 99.5], CENTER0) == ["valid", "valid"]
    assert run_x([100.0, -0.6], CENTER0) == ["invalid", "invalid"]  # x=100 is valid for edge0 but not pixel-center
    assert run_x([100.0], EDGE0) == ["valid"]
    assert run_y([-0.5, 49.5], CENTER0) == ["valid", "valid"]
    assert run_y([50.0], CENTER0) == ["invalid"]


def test_exact_boundaries_one_based():
    assert run_x([1.0, 101.0], EDGE1) == ["valid", "valid"]
    assert run_x([0.5, 101.5], EDGE1) == ["invalid", "invalid"]
    assert run_x([0.5, 100.5], CENTER1) == ["valid", "valid"]  # MATLAB-style pixel centres
    assert run_x([0.4, 101.0], CENTER1) == ["invalid", "invalid"]
    assert run_x([0.0], CENTER1) == ["invalid"]  # a zero coordinate is out of range for one-based centres
    assert run_x([0.0], CENTER0) == ["valid"]


# ---- tolerance --------------------------------------------------------------- #
def test_tolerance_just_inside_and_outside_edge0():
    assert run_x([101.0, -1.0], EDGE0, tol=1.0) == ["valid", "valid"]
    assert run_x([101.01, -1.01], EDGE0, tol=1.0) == ["invalid", "invalid"]
    assert run_x([100.0001], EDGE0, tol=0.0) == ["invalid"]
    assert run_x([100.4999, -0.4999], EDGE0, tol=0.5) == ["valid", "valid"]
    assert run_x([100.5001], EDGE0, tol=0.5) == ["invalid"]


def test_tolerance_applies_to_pixel_center_bounds_and_vertical_axis():
    assert run_x([100.5, -1.5], CENTER0, tol=1.0) == ["valid", "valid"]
    assert run_x([100.51], CENTER0, tol=1.0) == ["invalid"]
    assert run_y([51.0, -1.0], EDGE0, tol=1.0) == ["valid", "valid"]
    assert run_y([51.01], EDGE0, tol=1.0) == ["invalid"]


def test_negative_tolerance_rejected():
    with pytest.raises(CoordinateValidationError):
        validate_coordinates(pd.Series([1.0]), pd.Series([1.0]), boundary_tolerance_px=-1)


# ---- unresolved conventions never claim validity or unjustified invalidity -------- #
def test_unresolved_reference_gives_unverified_not_valid():
    c = conv(0, None)  # base known, reference unresolved: union [-0.5, 100]
    assert run_x([-0.5, 50.0, 100.0], c) == ["unverified"] * 3
    assert run_x([100.5, -0.6], c) == ["invalid", "invalid"]  # outside every interpretation


def test_unresolved_base_gives_unverified_not_valid():
    c = conv(None, "continuous_edge")  # union [0, 101]
    assert run_x([0.0, 101.0], c) == ["unverified", "unverified"]
    assert run_x([101.5, -0.1], c) == ["invalid", "invalid"]


def test_unresolved_reference_and_base():
    c = conv(None, None)  # union [-0.5, 101]
    assert run_x([-0.5, 101.0], c) == ["unverified", "unverified"]
    assert run_x([-0.6, 101.1], c) == ["invalid", "invalid"]


def test_unresolved_origin_includes_centre_candidate():
    c = conv(0, "continuous_edge", origin=None)  # union of corner [0,100] and centre [-50,50]
    assert run_x([-50.0, 100.0], c) == ["unverified", "unverified"]
    assert run_x([-50.1], c) == ["invalid"]


def test_unresolved_axis_assignment_is_suspicious_not_invalid():
    c = conv(0, "continuous_edge", swapped=None)
    res = validate_coordinates(
        pd.Series([30.0, 150.0, 500.0, 10.0]), pd.Series([150.0, 10.0, 500.0, 10.0]), width=200, height=100, convention=c, boundary_tolerance_px=0
    )
    # row0: y=150>H as mapped, fine if exchanged -> suspicious; row1: fine as mapped -> unverified (never valid)
    # row2: out of range under both assignments -> invalid; row3: unverified
    assert statuses(res) == ["suspicious", "unverified", "invalid", "unverified"]
    assert "out_of_bounds_axis_assignment_unresolved" in res.row_flags["reasons"].iloc[0]
    assert res.summary["bounds_resolved"] is False


def test_fully_resolved_convention_reports_resolved_bounds():
    res = validate_coordinates(pd.Series([1.0]), pd.Series([1.0]), width=100, height=50, convention=EDGE0)
    assert res.summary["bounds_resolved"] is True and statuses(res) == ["valid"]


def test_centre_origin_pixel_bounds():
    c = conv(None, None, origin="center")
    assert run_x([-50.0, 50.0], c) == ["valid", "valid"]
    assert run_x([50.5], c) == ["invalid"]


def test_normalized_origin_unresolved_never_valid():
    c = CoordinateConvention(units="normalized")
    res = validate_coordinates(pd.Series([0.5, -0.7, 1.5, -1.5]), pd.Series([0.5] * 4), convention=c)
    assert statuses(res) == ["unverified", "unverified", "invalid", "invalid"]


def test_unknown_units_never_invalid_for_out_of_range():
    res = validate_coordinates(pd.Series([5000.0, 10.0]), pd.Series([10.0, 10.0]), width=100, height=50)
    assert statuses(res) == ["suspicious", "unverified"]
    assert res.summary["status_counts"]["invalid"] == 0
    assert res.unresolved


def test_unresolved_origin_does_not_block_valid_for_known_corner_origin_difference():
    # top_left vs bottom_left give identical extents, so either resolves bounds; orientation is not certified.
    assert run_x([50.0], conv(0, "continuous_edge", origin="bottom_left")) == ["valid"]


# ---- missing dimensions --------------------------------------------------------- #
def test_missing_image_size_gives_unverified():
    res = validate_coordinates(pd.Series([10.0]), pd.Series([10.0]), convention=EDGE0)
    assert statuses(res) == ["unverified"]
    assert res.summary["n_rows_bounds_checked"] == 0
    assert res.summary["n_rows_without_valid_image_size"] == 1


def test_partially_missing_or_nonpositive_dimensions_per_row():
    res = validate_coordinates(
        pd.Series([10.0, 10.0, 10.0]), pd.Series([10.0, 10.0, 10.0]),
        width=pd.Series([100.0, np.nan, 0.0]), height=pd.Series([50.0, 50.0, 50.0]), convention=EDGE0,
    )
    assert statuses(res) == ["valid", "unverified", "unverified"]
    assert res.summary["n_rows_without_valid_image_size"] == 2


def test_dimension_length_mismatch_raises():
    with pytest.raises(CoordinateValidationError):
        validate_coordinates(pd.Series([1.0, 2.0]), pd.Series([1.0, 2.0]), width=[100], height=50)


# ---- retained earlier tests --------------------------------------------------------- #
def test_valid_pixel_coordinates():
    res = validate_coordinates(pd.Series([10.0, 99.5]), pd.Series([5.0, 49.0]), width=100, height=50, convention=PIXEL0)
    assert statuses(res) == ["valid", "valid"]
    assert res.summary["n_rows_bounds_checked"] == 2


def test_invalid_pixel_coordinates_with_declared_convention():
    x = pd.Series([-5.0, 150.0, np.nan])
    y = pd.Series([10.0, 10.0, 10.0])
    res = validate_coordinates(x, y, width=100, height=50, convention=PIXEL0)
    assert statuses(res) == ["invalid", "invalid", "invalid"]
    assert "out_of_image_bounds" in res.row_flags["reasons"].iloc[0]
    assert "missing_coordinate" in res.row_flags["reasons"].iloc[2]


def test_non_numeric_value_is_invalid():
    res = validate_coordinates(pd.Series(["abc", 5.0], dtype=object), pd.Series([1.0, 1.0]), width=100, height=50, convention=PIXEL0)
    assert statuses(res)[0] == "invalid"
    assert "non_numeric_coordinate" in res.row_flags["reasons"].iloc[0]


def test_normalized_range():
    c = CoordinateConvention(units="normalized", origin="top_left")
    res = validate_coordinates(pd.Series([0.2, 1.5]), pd.Series([0.5, 0.5]), convention=c)
    assert statuses(res) == ["valid", "invalid"]
    assert "out_of_normalized_range" in res.row_flags["reasons"].iloc[1]


def test_swap_hint_is_reported_but_not_applied():
    x = pd.Series([30.0, 40.0, 50.0, 60.0])
    y = pd.Series([150.0, 170.0, 180.0, 190.0])
    res = validate_coordinates(x, y, width=200, height=100)
    assert any("swapped" in h for h in res.hints)
    assert res.summary["swap_diagnostic"]["fraction_in_range_as_mapped"] == 0.0
    assert res.summary["swap_diagnostic"]["fraction_in_range_if_axes_exchanged"] == 1.0
    assert statuses(res) == ["suspicious"] * 4


def test_declared_swap_changes_checks_only():
    c = conv(0, "continuous_edge", swapped=True)
    res = validate_coordinates(pd.Series([30.0, 40.0]), pd.Series([150.0, 170.0]), width=200, height=100, convention=c)
    assert statuses(res) == ["valid", "valid"]
    assert res.summary["axes_swapped_for_checks"] is True


def test_sentinel_pair_is_suspicious():
    res = validate_coordinates(pd.Series([0.0, 5.0]), pd.Series([0.0, 5.0]), width=100, height=50, convention=PIXEL0)
    assert statuses(res) == ["suspicious", "valid"]


def test_units_hint_for_unit_interval_values():
    res = validate_coordinates(pd.Series([0.1, 0.9]), pd.Series([0.2, 0.8]))
    assert any("normalized" in h for h in res.hints)


def test_invalid_convention_values_raise():
    with pytest.raises(ValueError):
        CoordinateConvention(units="meters")
    with pytest.raises(ValueError):
        CoordinateConvention.from_mapping({"index_base": 2})
    with pytest.raises(ValueError):
        CoordinateConvention(xy_swapped="yes")
    with pytest.raises(ValueError):
        CoordinateConvention(pixel_reference="corner")


def test_nested_cells_raise():
    with pytest.raises(CoordinateValidationError):
        validate_coordinates(pd.Series([[1, 2], [3]], dtype=object), pd.Series([1.0, 2.0]))


def test_length_mismatch_raises():
    with pytest.raises(CoordinateValidationError):
        validate_coordinates(pd.Series([1.0]), pd.Series([1.0, 2.0]))


def test_dataframe_wrapper_checks_arguments():
    df = pd.DataFrame({"fx": [10.0], "fy": [5.0], "w": [100], "h": [50]})
    ok = validate_dataframe_coordinates(df, "fx", "fy", width_col="w", height_col="h", convention=PIXEL0)
    assert statuses(ok) == ["valid"]
    with pytest.raises(CoordinateValidationError):
        validate_dataframe_coordinates(df, "fx", "fy", width_col="w", height_col="h", image_size=(100, 50))
    with pytest.raises(CoordinateValidationError):
        validate_dataframe_coordinates(df, "nope", "fy")
    with pytest.raises(CoordinateValidationError):
        validate_dataframe_coordinates(df, "fx", "fy", width_col="w")


# ---- attach_image_dimensions ------------------------------------------------------------ #
def _attach(ids, meta, **kw):
    return attach_image_dimensions(pd.Series(ids) if not isinstance(ids, pd.Series) else ids, meta,
                                   meta_image_col="img", width_col="w", height_col="h", **kw)


def test_attach_lookup_by_key_not_row_order_and_preserves_index():
    ids = pd.Series(["b", "a", "b"], index=[10, 11, 12])
    meta = pd.DataFrame({"img": ["a", "b"], "w": [100, 200], "h": [50, 100]})
    w, h = _attach(ids, meta)
    assert w.tolist() == [200, 100, 200] and h.tolist() == [100, 50, 100]
    assert list(w.index) == [10, 11, 12]


def test_attach_identical_duplicates_are_collapsed_consistently():
    meta = pd.DataFrame({"img": ["a", "a", "b"], "w": [100, 100.0, 200], "h": [50, 50.0, 100]})
    w, h, rep = _attach(["a", "b"], meta, return_report=True)
    assert w.tolist() == [100, 200]
    assert rep.n_metadata_exact_duplicate_rows == 1
    assert rep.n_ids_with_conflicting_dimensions == 0


def test_attach_conflicting_dimensions_raise_by_default_and_name_ids():
    meta = pd.DataFrame({"img": ["a", "a", "b"], "w": [100, 101, 200], "h": [50, 50, 100]})
    with pytest.raises(CoordinateValidationError) as exc:
        _attach(["a"], meta)
    assert "'a'" in str(exc.value)


def test_attach_conflicts_can_be_excluded_and_are_reported():
    meta = pd.DataFrame({"img": ["a", "a", "b"], "w": [100, 101, 200], "h": [50, 50, 100]})
    w, h, rep = _attach(["a", "b", "a"], meta, on_conflict="exclude", return_report=True)
    assert np.isnan(w.iloc[0]) and w.iloc[1] == 200 and np.isnan(w.iloc[2])
    assert rep.n_ids_with_conflicting_dimensions == 1
    assert rep.conflicting_id_examples == ["a"]
    assert rep.n_fixation_rows_metadata_unusable == 2
    assert rep.conflict_policy == "exclude"


def test_attach_reports_unmatched_and_missing_ids_and_unused_metadata():
    meta = pd.DataFrame({"img": ["a", "b", "unused"], "w": [100, 200, 10], "h": [50, 100, 10]})
    w, h, rep = _attach(["a", "z", "z", None], meta, return_report=True)
    assert w.iloc[0] == 100 and w.iloc[1:].isna().all()
    assert rep.n_fixation_rows_id_not_in_metadata == 2
    assert rep.n_unmatched_unique_ids == 1 and rep.unmatched_id_examples == ["z"]
    assert rep.n_fixation_rows_missing_id == 1
    assert rep.n_metadata_ids_without_fixations == 2  # 'b' and 'unused'


def test_attach_invalid_metadata_dimensions_carry_no_information():
    meta = pd.DataFrame({"img": ["a", "a", "b", "c"], "w": [100, np.nan, 0, "bad"], "h": [50, np.nan, 10, 10]})
    w, h, rep = _attach(["a", "b", "c"], meta, return_report=True)
    assert w.iloc[0] == 100 and np.isnan(w.iloc[1]) and np.isnan(w.iloc[2])  # 'a' unaffected by its NaN row
    assert rep.n_ids_with_conflicting_dimensions == 0
    assert rep.n_metadata_ids_with_invalid_dimensions == 2
    assert rep.n_fixation_rows_metadata_unusable == 2


def test_attach_does_not_coerce_id_types():
    meta_numeric = pd.DataFrame({"img": [1], "w": [100], "h": [50]})
    with pytest.raises(CoordinateValidationError):
        _attach(["1"], meta_numeric)  # str vs int
    ok_w, _ = _attach([1, 2], pd.DataFrame({"img": [1.0, 2.0], "w": [10, 20], "h": [5, 6]}))  # int vs float is fine
    assert ok_w.tolist() == [10, 20]
    with pytest.raises(CoordinateValidationError):
        _attach(pd.Series([1, "a"], dtype=object), pd.DataFrame({"img": [1, "a"], "w": [1, 1], "h": [1, 1]}))  # mixed ids
    with pytest.raises(CoordinateValidationError):
        _attach(pd.Series(["a"], dtype="category"), pd.DataFrame({"img": ["a"], "w": [1], "h": [1]}))


def test_attach_missing_column_and_bad_policy():
    meta = pd.DataFrame({"img": ["a"], "w": [1]})
    with pytest.raises(CoordinateValidationError):
        _attach(["a"], meta)
    with pytest.raises(CoordinateValidationError):
        _attach(["a"], pd.DataFrame({"img": ["a"], "w": [1], "h": [1]}), on_conflict="first")


def test_unmatched_dimensions_make_rows_unverified_in_validation():
    ids = pd.Series(["a", "z"])
    meta = pd.DataFrame({"img": ["a"], "w": [100], "h": [50]})
    w, h = _attach(ids, meta)
    res = validate_coordinates(pd.Series([10.0, 10.0]), pd.Series([10.0, 10.0]), width=w, height=h, convention=EDGE0)
    assert statuses(res) == ["valid", "unverified"]
