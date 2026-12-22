"""Tests for dataset loading, mapping and inspection (synthetic data only; written, not executed)."""
import json

import numpy as np
import pandas as pd
import pytest

from src.data.dataset_inspection import (
    build_inspection_summary,
    check_column_mapping,
    inspect_fixation_order,
    render_markdown_report,
    summarize_numeric,
    summarize_table,
)
from src.data.dataset_loader import (
    DatasetConfigError,
    UnsupportedFormatError,
    explode_list_columns,
    load_dataset,
    parse_config,
    read_table,
)


def make_config(files, mapping, convention=None):
    return parse_config(
        {
            "dataset": {"root_dir": None, "files": files},
            "column_mapping": mapping,
            "coordinate_convention": convention or {},
            "inspection": {},
        }
    )


FIX = {"alias": "fix", "path": "fix.csv"}
META = {"alias": "meta", "path": "meta.csv"}
PIXEL0 = {"units": "pixel", "index_base": 0, "origin": "top_left", "xy_swapped": False, "pixel_reference": "continuous_edge"}


# ---- missing values and duplicates ---------------------------------------- #
def test_summarize_table_missing_and_duplicates():
    df = pd.DataFrame({"a": [1, 1, 2, None], "b": ["x", "x", "y", " "]})
    s = summarize_table(df, "t")
    cols = {c["name"]: c for c in s["columns"]}
    assert s["n_rows"] == 4 and s["n_columns"] == 2
    assert cols["a"]["n_missing"] == 1
    assert cols["b"]["n_blank_strings"] == 1
    assert s["n_duplicate_rows"] == 1
    assert s["n_rows_in_duplicate_groups"] == 2


def test_summarize_table_handles_nested_cells():
    df = pd.DataFrame({"x": [[1, 2], [1, 2], [3]], "id": [1, 1, 2]})
    s = summarize_table(df, "nested")
    assert s["nested_columns"] == ["x"]
    assert s["n_duplicate_rows"] == 1


def test_summarize_numeric_reports_non_numeric_and_inf():
    s = summarize_numeric(pd.Series([1.0, "bad", np.inf, None], dtype=object), name="v")
    assert s["n_non_numeric"] == 1 and s["n_infinite"] == 1 and s["n_missing"] == 1 and s["n_finite"] == 1


# ---- config parsing / unrecognized mappings -------------------------------- #
def test_unrecognized_logical_key_raises():
    with pytest.raises(DatasetConfigError):
        make_config([FIX], {"not_a_key": "x"})


def test_unknown_file_alias_in_mapping_raises():
    with pytest.raises(DatasetConfigError):
        make_config([FIX], {"image_id": {"file": "ghost", "column": "id"}})


def test_multiple_refs_require_explicit_files():
    with pytest.raises(DatasetConfigError):
        make_config([FIX, META], {"image_id": [{"column": "a"}, {"file": "meta", "column": "b"}]})


def test_check_column_mapping_statuses_and_suggestions():
    fix = pd.DataFrame({"fx": [1.0], "fy": [2.0], "subj": [1]})
    fix2 = pd.DataFrame({"subj": [1]})
    cfg = make_config(
        [FIX, {"alias": "fix2", "path": "f2.csv"}, {"alias": "ghost", "path": "g.csv"}],
        {
            "fixation_x": {"file": "fix", "column": "fx"},
            "fixation_y": {"file": "fix", "column": "fyy"},  # typo
            "image_id": {"file": "ghost", "column": "id"},  # alias declared but not loaded
            "participant_id": "subj",  # exists in two tables
        },
    )
    rep = check_column_mapping(cfg, {"fix": fix, "fix2": fix2})
    assert rep["fixation_x"]["status"] == "ok"
    assert rep["fixation_y"]["status"] == "column_not_found"
    assert rep["fixation_y"]["entries"][0]["suggestions"] == ["fy"]
    assert rep["image_id"]["status"] == "file_not_found"
    assert rep["participant_id"]["status"] == "ambiguous_file"
    assert rep["fixation_order"]["status"] == "unmapped"


# ---- optional columns ------------------------------------------------------ #
def test_missing_optional_columns_make_sections_unavailable():
    fix = pd.DataFrame({"fx": [1.0, 2.0], "fy": [3.0, 4.0]})
    cfg = make_config([FIX], {"fixation_x": "fx", "fixation_y": "fy"})
    summary = build_inspection_summary(cfg, {"fix": fix})
    assert summary["fixation_order"]["status"] == "unavailable"
    assert summary["duration"]["status"] == "unavailable"
    assert summary["identifiers"]["image_id"]["status"] == "unavailable"
    assert summary["coordinates"]["status"] == "ok"
    assert any("fixation_order" in q for q in summary["unresolved_questions"])
    assert isinstance(render_markdown_report(summary), str)


# ---- multiple files --------------------------------------------------------- #
def test_multiple_files_overlap_dimension_join_and_validation():
    fix = pd.DataFrame(
        {"image_id": ["a", "a", "b", "c"], "subj": [1, 1, 2, 2], "fx": [10, 20, 30, 500], "fy": [5, 6, 7, 8]}
    )
    meta = pd.DataFrame({"img": ["a", "b", "d"], "w": [100, 200, 100], "h": [50, 100, 50]})
    cfg = make_config(
        [FIX, META],
        {
            "image_id": [{"file": "fix", "column": "image_id"}, {"file": "meta", "column": "img"}],
            "participant_id": {"file": "fix", "column": "subj"},
            "fixation_x": {"file": "fix", "column": "fx"},
            "fixation_y": {"file": "fix", "column": "fy"},
            "image_width": {"file": "meta", "column": "w"},
            "image_height": {"file": "meta", "column": "h"},
        },
        PIXEL0,
    )
    summary = build_inspection_summary(cfg, {"fix": fix, "meta": meta})
    overlap = summary["identifiers"]["image_id"]["cross_table_overlap"][0]
    assert (overlap["n_in_both"], overlap["n_only_in_a"], overlap["n_only_in_b"]) == (2, 1, 1)
    counts = summary["coordinates"]["validation"]["status_counts"]
    assert counts == {"valid": 3, "unverified": 1, "suspicious": 0, "invalid": 0}  # image 'c' has no dimensions
    assert summary["image_dimensions"]["n_images_with_conflicting_dimensions"] == 0
    assert "joined" in summary["coordinates"]["dimension_source"]
    json.dumps(summary, default=str)  # structure is serialisable (via fallback for numpy scalars)


def test_invalid_coordinates_with_dimensions_in_same_table():
    df = pd.DataFrame({"fx": [10.0, 500.0], "fy": [5.0, 5.0], "w": [100, 100], "h": [50, 50]})
    cfg = make_config([FIX], {"fixation_x": "fx", "fixation_y": "fy", "image_width": "w", "image_height": "h"}, PIXEL0)
    summary = build_inspection_summary(cfg, {"fix": df})
    assert summary["coordinates"]["validation"]["status_counts"]["invalid"] == 1
    assert summary["coordinates"]["examples"][0]["row_position"] == 1


def test_coordinates_skipped_when_unmapped():
    cfg = make_config([FIX], {"image_id": "a"})
    summary = build_inspection_summary(cfg, {"fix": pd.DataFrame({"a": [1]})})
    assert summary["coordinates"]["status"] == "skipped"


# ---- fixation order --------------------------------------------------------- #
def test_inspect_fixation_order_group_checks():
    df = pd.DataFrame(
        {"img": ["a", "a", "a", "b", "b"], "p": [1, 1, 1, 1, 1], "ord": [1, 2, 2, 2, 4]}
    )
    out = inspect_fixation_order(df, "ord", ["img", "p"])
    assert out["n_groups"] == 2
    assert out["n_groups_with_duplicate_order_values"] == 1
    assert out["n_groups_non_contiguous"] == 1
    assert out["n_groups_not_monotonic_in_file_order"] == 0
    assert out["start_value_counts"] == {"1.0": 1, "2.0": 1}


# ---- loader ------------------------------------------------------------------ #
def test_read_table_csv_tsv_json(tmp_path):
    df = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})
    df.to_csv(tmp_path / "t.csv", index=False)
    df.to_csv(tmp_path / "t.tsv", index=False, sep="\t")
    (tmp_path / "t.json").write_text(json.dumps({"data": {"rows": [{"a": 1}, {"a": 2}]}}))
    assert read_table(tmp_path / "t.csv").equals(df)
    assert read_table(tmp_path / "t.tsv").equals(df)
    assert read_table(tmp_path / "t.json", record_path="data.rows")["a"].tolist() == [1, 2]
    with pytest.raises(UnsupportedFormatError):
        read_table(tmp_path / "t.json")  # not a list of records and no record_path


def test_read_table_errors(tmp_path):
    (tmp_path / "t.mat").write_bytes(b"x")
    with pytest.raises(UnsupportedFormatError):
        read_table(tmp_path / "t.mat")
    with pytest.raises(FileNotFoundError):
        read_table(tmp_path / "missing.csv")


def test_load_dataset_requires_paths_and_resolves_root(tmp_path):
    empty = make_config([{"alias": "fix", "path": None}], {})
    with pytest.raises(DatasetConfigError):
        load_dataset(empty)
    pd.DataFrame({"a": [1]}).to_csv(tmp_path / "fix.csv", index=False)
    cfg = make_config([FIX], {})
    assert list(load_dataset(cfg, root_dir=tmp_path)["fix"].columns) == ["a"]
    with pytest.raises(FileNotFoundError):
        load_dataset(make_config([META], {}), root_dir=tmp_path)


def test_explode_list_columns_is_explicit_and_checks_lengths():
    df = pd.DataFrame({"id": [1, 2], "X": [[1, 2], [3]], "Y": [[4, 5], [6]]})
    out = explode_list_columns(df, ["X", "Y"])
    assert len(out) == 3
    assert out["_list_position"].tolist() == [0, 1, 0]
    with pytest.raises(ValueError):
        explode_list_columns(pd.DataFrame({"X": [[1, 2]], "Y": [[1]]}), ["X", "Y"])
    with pytest.raises(ValueError):
        explode_list_columns(pd.DataFrame({"X": [1], "Y": [[1]]}), ["X", "Y"])


# ---- image metadata relationships in the inspection summary ---------------------- #
def _meta_config():
    return make_config(
        [FIX, META],
        {
            "image_id": [{"file": "fix", "column": "image_id"}, {"file": "meta", "column": "img"}],
            "fixation_x": {"file": "fix", "column": "fx"},
            "fixation_y": {"file": "fix", "column": "fy"},
            "image_width": {"file": "meta", "column": "w"},
            "image_height": {"file": "meta", "column": "h"},
        },
        PIXEL0,
    )


def test_inspection_reports_conflicting_duplicate_and_unmatched_metadata():
    fix = pd.DataFrame({"image_id": ["a", "a", "b", "z"], "fx": [10, 20, 30, 40], "fy": [5, 5, 5, 5]})
    meta = pd.DataFrame({"img": ["a", "a", "b", "b"], "w": [100, 101, 200, 200], "h": [50, 50, 100, 100]})
    summary = build_inspection_summary(_meta_config(), {"fix": fix, "meta": meta})
    coords = summary["coordinates"]
    join = coords["dimension_join"]
    assert join["n_ids_with_conflicting_dimensions"] == 1 and join["conflicting_id_examples"] == ["a"]
    assert join["n_metadata_exact_duplicate_rows"] == 1
    assert join["n_fixation_rows_id_not_in_metadata"] == 1 and join["unmatched_id_examples"] == ["z"]
    # rows of 'a' (conflict) and 'z' (unmatched) cannot be bounds-checked; only 'b' is valid
    assert coords["validation"]["status_counts"] == {"valid": 1, "unverified": 3, "suspicious": 0, "invalid": 0}
    assert any("conflicting dimensions" in q for q in summary["unresolved_questions"])
    assert any("no match" in q for q in summary["unresolved_questions"])
    assert summary["image_dimensions"]["n_images_with_conflicting_dimensions"] == 1
    assert summary["image_dimensions"]["n_exact_duplicate_id_dimension_rows"] == 1


def test_inspection_id_type_mismatch_is_reported_not_coerced():
    fix = pd.DataFrame({"image_id": ["1", "2"], "fx": [1, 2], "fy": [1, 2]})
    meta = pd.DataFrame({"img": [1, 2], "w": [100, 100], "h": [50, 50]})
    summary = build_inspection_summary(_meta_config(), {"fix": fix, "meta": meta})
    assert summary["coordinates"]["dimension_join"] is None
    assert any("incompatible" in n for n in summary["coordinates"]["notes"])
    assert summary["coordinates"]["validation"]["status_counts"]["valid"] == 0


def test_unresolved_pixel_reference_never_yields_valid_in_summary():
    df = pd.DataFrame({"fx": [10.0], "fy": [5.0], "w": [100], "h": [50]})
    conv = dict(PIXEL0, pixel_reference=None)
    cfg = make_config([FIX], {"fixation_x": "fx", "fixation_y": "fy", "image_width": "w", "image_height": "h"}, conv)
    summary = build_inspection_summary(cfg, {"fix": df})
    assert summary["coordinates"]["validation"]["status_counts"]["valid"] == 0
    assert summary["coordinates"]["validation"]["bounds_resolved"] is False
