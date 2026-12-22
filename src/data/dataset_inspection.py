"""Dataset inspection for COCO-FreeView (schema-agnostic).

Everything reported here is *computed from the files the user supplies*. No
dataset property is assumed. Optional logical keys that are unmapped simply
make the corresponding section ``unavailable``.

CLI (after the user has configured real files)::

    python -m src.data.dataset_inspection --config configs/dataset_config.yaml \
        --output-dir outputs/dataset_inspection
"""
from __future__ import annotations

import argparse
import difflib
import itertools
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from src.data.coordinate_validation import (
    CoordinateConvention,
    CoordinateValidationError,
    attach_image_dimensions,
    validate_coordinates,
)
from src.data.dataset_loader import LOGICAL_KEYS, DatasetConfig, load_config, load_dataset
from src.utils.io_utils import ensure_dir, save_json

OPTIONAL_KEYS = ("fixation_order", "duration", "image_width", "image_height")
Resolved = dict[str, list[tuple[str, str]]]  # logical key -> [(table alias, column), ...]


# --------------------------------------------------------------------------- #
# Generic helpers
# --------------------------------------------------------------------------- #
def _is_nested(value: Any) -> bool:
    return isinstance(value, (list, tuple, set, dict, np.ndarray))


def nested_columns(df: pd.DataFrame) -> list[str]:
    """Names of columns holding list-like / dict-like cells."""
    out = []
    for i, name in enumerate(df.columns):
        s = df.iloc[:, i]
        if s.dtype == object and s.map(_is_nested).any():
            out.append(str(name))
    return out


def _hashable_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Copy of ``df`` where nested cells are replaced by their repr (for duplicated/unique)."""
    out = df.copy()
    for i in range(out.shape[1]):
        s = out.iloc[:, i]
        if s.dtype == object and s.map(_is_nested).any():
            out.isetitem(i, s.map(lambda v: repr(v) if _is_nested(v) else v))
    return out


def _describe_counts(counts: pd.Series) -> dict[str, float] | None:
    if len(counts) == 0:
        return None
    return {
        "min": int(counts.min()),
        "median": float(counts.median()),
        "mean": float(counts.mean()),
        "max": int(counts.max()),
    }


def _col_in(resolved: Resolved, key: str, alias: str) -> str | None:
    for a, c in resolved.get(key, []):
        if a == alias:
            return c
    return None


def _primary(resolved: Resolved, key: str) -> tuple[str, str] | None:
    entries = resolved.get(key, [])
    return entries[0] if entries else None


# --------------------------------------------------------------------------- #
# Per-table summary
# --------------------------------------------------------------------------- #
def summarize_table(df: pd.DataFrame, name: str) -> dict[str, Any]:
    """Row/column counts, dtypes, missing values and duplicate rows for one table."""
    nested = set(nested_columns(df))
    hashable = _hashable_frame(df) if nested else df
    n_rows = len(df)
    columns = []
    for i, col in enumerate(df.columns):
        s = hashable.iloc[:, i]
        n_missing = int(s.isna().sum())
        entry: dict[str, Any] = {
            "name": str(col),
            "dtype": str(df.iloc[:, i].dtype),
            "n_missing": n_missing,
            "pct_missing": (100.0 * n_missing / n_rows) if n_rows else None,
            "n_unique": int(s.nunique(dropna=True)),
            "contains_nested_values": str(col) in nested,
        }
        if pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s):
            entry["n_blank_strings"] = int(s.map(lambda v: isinstance(v, str) and v.strip() == "").sum())
        columns.append(entry)
    if n_rows and df.shape[1]:
        n_dup = int(hashable.duplicated(keep="first").sum())
        n_in_groups = int(hashable.duplicated(keep=False).sum())
    else:
        n_dup = n_in_groups = 0
    return {
        "name": name,
        "n_rows": n_rows,
        "n_columns": int(df.shape[1]),
        "duplicate_column_names": [str(c) for c in df.columns[df.columns.duplicated()]],
        "n_duplicate_rows": n_dup,
        "n_rows_in_duplicate_groups": n_in_groups,
        "nested_columns": sorted(nested),
        "columns": columns,
    }


def summarize_numeric(series: pd.Series, *, name: str | None = None) -> dict[str, Any]:
    """Descriptive statistics for a (supposedly) numeric column; reports non-numeric entries."""
    if series.dtype == object and series.map(_is_nested).any():
        return {"status": "skipped", "reason": "contains nested (list-like) values"}
    num = pd.to_numeric(series, errors="coerce")
    present = series.notna()
    arr = num.to_numpy(dtype=float, na_value=np.nan)
    finite = arr[np.isfinite(arr)]
    out: dict[str, Any] = {
        "status": "ok",
        "name": name,
        "n_rows": int(len(series)),
        "n_missing": int((~present).sum()),
        "n_non_numeric": int((present & num.isna()).sum()),
        "n_infinite": int(np.isinf(arr).sum()),
        "n_finite": int(finite.size),
    }
    if finite.size:
        qs = np.quantile(finite, [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
        out.update(
            min=float(finite.min()),
            max=float(finite.max()),
            mean=float(finite.mean()),
            std=float(finite.std(ddof=1)) if finite.size > 1 else None,
            quantiles={k: float(v) for k, v in zip(("q01", "q05", "q25", "q50", "q75", "q95", "q99"), qs)},
            fraction_integer_valued=float(np.mean(finite == np.round(finite))),
        )
    return out


# --------------------------------------------------------------------------- #
# Column mapping
# --------------------------------------------------------------------------- #
def check_column_mapping(config: DatasetConfig, tables: Mapping[str, pd.DataFrame]) -> dict[str, dict[str, Any]]:
    """Check each logical key against the loaded tables. Never substitutes columns.

    Entry status: ok | file_not_found | column_not_found | ambiguous_file | duplicate_column_in_table.
    Key status: unmapped | the entries' common status (``ok``) or the first non-ok entry status.
    ``suggestions`` are close column-name matches for the user to consider; they are never applied.
    """
    report: dict[str, dict[str, Any]] = {}
    for key in LOGICAL_KEYS:
        entries = []
        for ref in config.column_mapping.get(key, []):
            e: dict[str, Any] = {
                "configured_file": ref.file,
                "configured_column": ref.column,
                "status": None,
                "resolved_file": None,
                "resolved_column": None,
                "detail": "",
                "suggestions": [],
            }
            if ref.file is not None:
                if ref.file not in tables:
                    e.update(status="file_not_found", detail=f"Table {ref.file!r} was not loaded.")
                else:
                    cols = list(tables[ref.file].columns)
                    if ref.column not in cols:
                        e.update(
                            status="column_not_found",
                            detail=f"Column {ref.column!r} not found in {ref.file!r}.",
                            suggestions=difflib.get_close_matches(ref.column, [str(c) for c in cols], n=3, cutoff=0.6),
                        )
                    elif cols.count(ref.column) > 1:
                        e.update(status="duplicate_column_in_table", detail=f"Column {ref.column!r} appears more than once in {ref.file!r}.")
                    else:
                        e.update(status="ok", resolved_file=ref.file, resolved_column=ref.column)
            else:
                hits = [a for a, t in tables.items() if ref.column in list(t.columns)]
                if len(hits) == 1:
                    if list(tables[hits[0]].columns).count(ref.column) > 1:
                        e.update(status="duplicate_column_in_table", detail=f"Column {ref.column!r} appears more than once in {hits[0]!r}.")
                    else:
                        e.update(status="ok", resolved_file=hits[0], resolved_column=ref.column)
                elif not hits:
                    all_cols = [str(c) for t in tables.values() for c in t.columns]
                    e.update(
                        status="column_not_found",
                        detail=f"Column {ref.column!r} not found in any loaded table.",
                        suggestions=difflib.get_close_matches(ref.column, all_cols, n=3, cutoff=0.6),
                    )
                else:
                    e.update(status="ambiguous_file", detail=f"Column {ref.column!r} exists in several tables {hits}; set 'file' explicitly.")
            entries.append(e)
        if not entries:
            status = "unmapped"
        else:
            bad = [e["status"] for e in entries if e["status"] != "ok"]
            status = bad[0] if bad else "ok"
        report[key] = {
            "logical_key": key,
            "optional": key in OPTIONAL_KEYS,
            "status": status,
            "entries": entries,
        }
    return report


def resolved_from_report(report: Mapping[str, Mapping[str, Any]]) -> Resolved:
    """Extract successfully resolved ``(alias, column)`` pairs from a mapping report."""
    out: Resolved = {}
    for key, rep in report.items():
        pairs = [(e["resolved_file"], e["resolved_column"]) for e in rep["entries"] if e["status"] == "ok"]
        if pairs:
            out[key] = pairs
    return out


# --------------------------------------------------------------------------- #
# Identifiers, order, duration, duplicates, dimensions
# --------------------------------------------------------------------------- #
def summarize_identifiers(tables: Mapping[str, pd.DataFrame], resolved: Resolved, max_listed: int = 20) -> dict[str, Any]:
    """Unique-id counts, records per id and cross-table overlap for image/participant ids."""
    out: dict[str, Any] = {}
    for key in ("image_id", "participant_id"):
        entries = resolved.get(key, [])
        if not entries:
            out[key] = {"status": "unavailable"}
            continue
        per_table: dict[str, Any] = {}
        id_sets: dict[str, set] = {}
        for alias, col in entries:
            s = tables[alias][col]
            if s.dtype == object and s.map(_is_nested).any():
                per_table[alias] = {"column": col, "status": "skipped", "reason": "nested values"}
                continue
            counts = s.value_counts(dropna=True)
            id_sets[alias] = set(counts.index)
            per_table[alias] = {
                "column": col,
                "status": "ok",
                "dtype": str(s.dtype),
                "n_missing": int(s.isna().sum()),
                "n_unique": int(counts.size),
                "records_per_id": _describe_counts(counts),
                "example_values": sorted(str(v) for v in counts.index)[:max_listed],
            }
        overlaps = []
        for a, b in itertools.combinations(id_sets, 2):
            sa, sb = id_sets[a], id_sets[b]
            overlaps.append(
                {
                    "tables": [a, b],
                    "dtypes": [per_table[a]["dtype"], per_table[b]["dtype"]],
                    "n_ids_a": len(sa),
                    "n_ids_b": len(sb),
                    "n_in_both": len(sa & sb),
                    "n_only_in_a": len(sa - sb),
                    "n_only_in_b": len(sb - sa),
                }
            )
        out[key] = {"status": "ok", "per_table": per_table, "cross_table_overlap": overlaps}

    # Image x participant structure, only where both live in one table.
    pairs_report: dict[str, Any] = {}
    for alias in tables:
        ic, pc = _col_in(resolved, "image_id", alias), _col_in(resolved, "participant_id", alias)
        if ic and pc and ic != pc:
            df = tables[alias][[ic, pc]].dropna()
            if any(df[c].map(_is_nested).any() for c in (ic, pc) if df[c].dtype == object):
                continue
            n_img, n_par = int(df[ic].nunique()), int(df[pc].nunique())
            pair_counts = df.groupby([ic, pc], sort=False).size()
            pairs_report[alias] = {
                "n_image_participant_pairs": int(pair_counts.size),
                "records_per_pair": _describe_counts(pair_counts),
                "images_per_participant": _describe_counts(df.groupby(pc)[ic].nunique()),
                "participants_per_image": _describe_counts(df.groupby(ic)[pc].nunique()),
                "fully_crossed": bool(pair_counts.size == n_img * n_par),
            }
    out["image_participant_structure"] = pairs_report or {"status": "unavailable"}
    return out


def inspect_fixation_order(df: pd.DataFrame, order_col: str, group_cols: Sequence[str]) -> dict[str, Any]:
    """Descriptive checks of a fixation-order column, within image/participant groups if available.

    Reports counts only; it does not decide whether the order is reliable.
    """
    values = summarize_numeric(df[order_col], name=order_col)
    out: dict[str, Any] = {"status": "ok", "column": order_col, "values": values, "grouping_columns": list(group_cols)}
    if values.get("status") != "ok" or values.get("n_finite", 0) == 0:
        return out
    if not group_cols:
        out["note"] = "No image/participant grouping available in this table; order checked globally only."
        return out
    tmp = df[list(group_cols)].copy()
    tmp["_order"] = pd.to_numeric(df[order_col], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    tmp = tmp[np.isfinite(tmp["_order"])]
    keys = list(group_cols)
    grp = tmp.groupby(keys, sort=False)["_order"]
    stats = grp.agg(["min", "max", "nunique", "size"])
    tmp["_neg"] = (grp.diff() < 0).to_numpy()
    out.update(
        n_groups=int(len(stats)),
        n_groups_with_duplicate_order_values=int((stats["nunique"] != stats["size"]).sum()),
        n_groups_non_contiguous=int(((stats["max"] - stats["min"] + 1) != stats["nunique"]).sum()),
        n_groups_not_monotonic_in_file_order=int(tmp.groupby(keys, sort=False)["_neg"].any().sum()),
        start_value_counts={str(k): int(v) for k, v in stats["min"].value_counts().head(5).items()},
    )
    return out


def inspect_duration(df: pd.DataFrame, duration_col: str) -> dict[str, Any]:
    """Numeric summary of the duration column. Units are NOT assumed."""
    out = {"status": "ok", "column": duration_col, "values": summarize_numeric(df[duration_col], name=duration_col)}
    num = pd.to_numeric(df[duration_col], errors="coerce") if out["values"].get("status") == "ok" else None
    if num is not None:
        out["n_zero"] = int((num == 0).sum())
        out["n_negative"] = int((num < 0).sum())
    out["note"] = "Duration units are not assumed; confirm from documentation."
    return out


def summarize_key_duplicates(tables: Mapping[str, pd.DataFrame], resolved: Resolved) -> dict[str, Any]:
    """Duplicate counts on mapped key combinations within the fixation table."""
    prim = _primary(resolved, "fixation_x")
    if prim is None:
        return {"status": "unavailable", "reason": "fixation_x not mapped"}
    alias = prim[0]
    df = tables[alias]
    out: dict[str, Any] = {"status": "ok", "table": alias}
    combos = {
        "image_participant_order": ("image_id", "participant_id", "fixation_order"),
        "image_participant_x_y": ("image_id", "participant_id", "fixation_x", "fixation_y"),
    }
    for name, keys in combos.items():
        cols = [_col_in(resolved, k, alias) for k in keys]
        if any(c is None for c in cols):
            out[name] = {"status": "unavailable", "missing_keys": [k for k, c in zip(keys, cols) if c is None]}
            continue
        sub = _hashable_frame(df[cols])
        out[name] = {
            "status": "ok",
            "columns": cols,
            "n_duplicate_rows": int(sub.duplicated(keep="first").sum()),
            "n_rows_in_duplicate_groups": int(sub.duplicated(keep=False).sum()),
        }
    return out


def inspect_image_dimensions(tables: Mapping[str, pd.DataFrame], resolved: Resolved) -> dict[str, Any]:
    """Summaries of mapped image width/height and per-image consistency."""
    w, h = _primary(resolved, "image_width"), _primary(resolved, "image_height")
    if w is None or h is None:
        return {"status": "unavailable", "reason": "image_width and/or image_height not mapped"}
    if w[0] != h[0]:
        return {"status": "unsupported", "reason": "image_width and image_height are in different tables"}
    alias = w[0]
    df = tables[alias]
    out: dict[str, Any] = {
        "status": "ok",
        "table": alias,
        "width": summarize_numeric(df[w[1]], name=w[1]),
        "height": summarize_numeric(df[h[1]], name=h[1]),
    }
    ic = _col_in(resolved, "image_id", alias)
    if ic:
        g = df.groupby(ic)[[w[1], h[1]]].nunique()
        out["n_images_with_conflicting_dimensions"] = int((g > 1).any(axis=1).sum())
        out["n_image_ids_with_multiple_rows"] = int((df[ic].value_counts() > 1).sum())
        out["n_exact_duplicate_id_dimension_rows"] = int(df[[ic, w[1], h[1]]].duplicated().sum())
    else:
        out["note"] = "image_id not mapped in this table; per-image consistency not checked."
    return out


# --------------------------------------------------------------------------- #
# Coordinates
# --------------------------------------------------------------------------- #
def inspect_coordinates(config: DatasetConfig, tables: Mapping[str, pd.DataFrame], resolved: Resolved) -> dict[str, Any]:
    """Run coordinate validation on the mapped fixation columns (no transformation)."""
    xs, ys = _primary(resolved, "fixation_x"), _primary(resolved, "fixation_y")
    if xs is None or ys is None:
        return {"status": "skipped", "reason": "fixation_x and/or fixation_y not mapped"}
    if xs[0] != ys[0]:
        return {"status": "skipped", "reason": "fixation_x and fixation_y are in different tables; rows cannot be paired"}
    alias, cx, cy = xs[0], xs[1], ys[1]
    df = tables[alias]
    try:
        convention = CoordinateConvention.from_mapping(config.coordinate_convention)
    except ValueError as exc:
        return {"status": "error", "reason": f"Invalid coordinate_convention: {exc}"}
    cc = config.coordinate_convention
    tol = cc.get("boundary_tolerance_px")
    ntol = cc.get("normalized_tolerance")

    notes: list[str] = []
    width = height = None
    source = "none"
    dimension_join: dict[str, Any] | None = None
    wc, hc = _col_in(resolved, "image_width", alias), _col_in(resolved, "image_height", alias)
    if wc and hc:
        width, height, source = df[wc], df[hc], f"columns in table {alias!r}"
    else:
        wp, hp = _primary(resolved, "image_width"), _primary(resolved, "image_height")
        if wp and hp and wp[0] == hp[0] and wp[0] != alias:
            fi, mi = _col_in(resolved, "image_id", alias), _col_in(resolved, "image_id", wp[0])
            if fi and mi:
                try:
                    width, height, join_report = attach_image_dimensions(
                        df[fi],
                        tables[wp[0]],
                        meta_image_col=mi,
                        width_col=wp[1],
                        height_col=hp[1],
                        on_conflict="exclude",
                        return_report=True,
                    )
                    source = f"joined from table {wp[0]!r} via image_id (key lookup, not row order)"
                    dimension_join = asdict(join_report)
                    if join_report.n_ids_with_conflicting_dimensions:
                        notes.append(
                            f"{join_report.n_ids_with_conflicting_dimensions} image id(s) have conflicting dimensions in "
                            f"{wp[0]!r} (e.g. {join_report.conflicting_id_examples[:5]}); their rows have no dimensions."
                        )
                    if join_report.n_fixation_rows_id_not_in_metadata:
                        notes.append(
                            f"{join_report.n_fixation_rows_id_not_in_metadata} fixation rows "
                            f"({join_report.n_unmatched_unique_ids} unique image ids, e.g. {join_report.unmatched_id_examples[:5]}) "
                            f"have no match in {wp[0]!r}."
                        )
                    if join_report.n_fixation_rows_missing_id:
                        notes.append(f"{join_report.n_fixation_rows_missing_id} fixation rows have a missing image id.")
                    if join_report.n_fixation_rows_metadata_unusable:
                        notes.append(
                            f"{join_report.n_fixation_rows_metadata_unusable} fixation rows match metadata with unusable dimensions."
                        )
                except CoordinateValidationError as exc:
                    notes.append(f"Image dimensions unavailable: {exc}")
            else:
                notes.append("Dimensions are in another table but image_id is not mapped in both tables; no join performed.")

    kwargs: dict[str, Any] = {}
    if tol is not None:
        kwargs["boundary_tolerance_px"] = tol
    if ntol is not None:
        kwargs["normalized_tolerance"] = ntol
    try:
        result = validate_coordinates(df[cx], df[cy], width=width, height=height, convention=convention, **kwargs)
    except CoordinateValidationError as exc:
        return {"status": "error", "reason": str(exc)}

    flags = result.row_flags
    status = flags["status"].to_numpy()
    pos = np.flatnonzero(np.isin(status, ("invalid", "suspicious")))[: int(config.inspection.get("max_examples", 10))]
    examples = [
        {
            "row_position": int(p),
            "x": df[cx].iloc[p],
            "y": df[cy].iloc[p],
            "status": str(status[p]),
            "reasons": str(flags["reasons"].iloc[p]),
        }
        for p in pos
    ]
    return {
        "status": "ok",
        "table": alias,
        "x_column": cx,
        "y_column": cy,
        "x_values": summarize_numeric(df[cx], name=cx),
        "y_values": summarize_numeric(df[cy], name=cy),
        "dimension_source": source,
        "dimension_join": dimension_join,
        "notes": notes,
        "validation": result.summary,
        "hints": result.hints,
        "unresolved": result.unresolved,
        "examples": examples,
    }


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def _collect_unresolved(summary: Mapping[str, Any]) -> list[str]:
    q: list[str] = []
    for key, rep in summary["column_mapping"].items():
        if rep["status"] == "unmapped":
            tag = "optional" if rep["optional"] else "NOT optional for coordinate/image analyses"
            q.append(f"Logical key '{key}' is unmapped ({tag}); dependent analyses are unavailable.")
        elif rep["status"] != "ok":
            for e in rep["entries"]:
                if e["status"] != "ok":
                    q.append(f"Mapping for '{key}': {e['status']} - {e['detail']} Suggestions: {e['suggestions'] or 'none'}")
    for alias, t in summary["files"].items():
        if t["nested_columns"]:
            q.append(f"Table '{alias}' has nested (list-like) cells in {t['nested_columns']}; they must be expanded explicitly before coordinate analysis.")
        if t["duplicate_column_names"]:
            q.append(f"Table '{alias}' has duplicate column names {t['duplicate_column_names']}.")
    coords = summary["coordinates"]
    if coords.get("status") == "ok":
        q.extend(coords["unresolved"])
        q.extend(coords["notes"])
        sc = coords["validation"]["status_counts"]
        if sc["invalid"] or sc["suspicious"]:
            q.append(f"{sc['invalid']} invalid and {sc['suspicious']} suspicious coordinate rows were flagged; review before analysis.")
        q.extend(coords["hints"])
    else:
        q.append(f"Coordinate validation {coords.get('status')}: {coords.get('reason')}")
    if summary["fixation_order"]["status"] == "unavailable":
        q.append("Fixation order unavailable: temporal/scanpath/saccade analyses cannot be justified.")
    return q


def build_inspection_summary(config: DatasetConfig, tables: Mapping[str, pd.DataFrame]) -> dict[str, Any]:
    """Run all inspections and return a JSON-serialisable summary dictionary."""
    max_listed = int(config.inspection.get("max_listed_values", 20))
    specs = {f.alias: f for f in config.files}
    files = {}
    for alias, df in tables.items():
        t = summarize_table(df, alias)
        spec = specs.get(alias)
        t["source_path"] = spec.path if spec else None
        files[alias] = t

    mapping = check_column_mapping(config, tables)
    resolved = resolved_from_report(mapping)

    order = {"status": "unavailable", "reason": "fixation_order not mapped"}
    prim = _primary(resolved, "fixation_order")
    if prim:
        a, c = prim
        groups = [g for g in (_col_in(resolved, "image_id", a), _col_in(resolved, "participant_id", a)) if g]
        order = inspect_fixation_order(tables[a], c, groups)

    duration = {"status": "unavailable", "reason": "duration not mapped"}
    prim = _primary(resolved, "duration")
    if prim:
        duration = inspect_duration(tables[prim[0]], prim[1])

    summary: dict[str, Any] = {
        "files": files,
        "column_mapping": mapping,
        "identifiers": summarize_identifiers(tables, resolved, max_listed),
        "key_duplicates": summarize_key_duplicates(tables, resolved),
        "fixation_order": order,
        "duration": duration,
        "image_dimensions": inspect_image_dimensions(tables, resolved),
        "coordinates": inspect_coordinates(config, tables, resolved),
    }
    summary["unresolved_questions"] = _collect_unresolved(summary)
    return summary


def _md_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> list[str]:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for r in rows:
        lines.append("| " + " | ".join(str(v) for v in r) + " |")
    return lines


def render_markdown_report(summary: Mapping[str, Any]) -> str:
    """Render a summary produced by :func:`build_inspection_summary` as Markdown."""
    L = ["# COCO-FreeView dataset inspection report (auto-generated)", "",
         "_All values below were computed from the supplied files; nothing is assumed._", "", "## 1. Files and columns", ""]
    for alias, t in summary["files"].items():
        L += [f"### `{alias}` ({t.get('source_path')})", "",
              f"Rows: {t['n_rows']} | Columns: {t['n_columns']} | Duplicate rows: {t['n_duplicate_rows']} "
              f"({t['n_rows_in_duplicate_groups']} rows in duplicate groups)", ""]
        L += _md_table(["column", "dtype", "missing", "% missing", "unique", "nested"],
                       [[c["name"], c["dtype"], c["n_missing"],
                         "n/a" if c["pct_missing"] is None else f"{c['pct_missing']:.2f}",
                         c["n_unique"], c["contains_nested_values"]] for c in t["columns"]])
        L.append("")
    L += ["## 2. Column mapping", ""]
    L += _md_table(["logical key", "status", "resolved", "detail"],
                   [[k, r["status"], "; ".join(f"{e['resolved_file']}.{e['resolved_column']}" for e in r["entries"] if e["status"] == "ok") or "-",
                     " ".join(e["detail"] for e in r["entries"] if e["detail"]) or "-"] for k, r in summary["column_mapping"].items()])
    L += ["", "## 3. Identifiers", ""]
    for key in ("image_id", "participant_id"):
        rep = summary["identifiers"][key]
        if rep["status"] != "ok":
            L.append(f"- `{key}`: unavailable")
            continue
        for alias, p in rep["per_table"].items():
            L.append(f"- `{key}` in `{alias}`: " + (f"{p['n_unique']} unique, {p['n_missing']} missing, records/id {p['records_per_id']}" if p["status"] == "ok" else p["reason"]))
        for o in rep["cross_table_overlap"]:
            L.append(f"  - overlap {o['tables']}: both={o['n_in_both']}, only first={o['n_only_in_a']}, only second={o['n_only_in_b']} (dtypes {o['dtypes']})")
    L += ["", f"Image x participant structure: {summary['identifiers']['image_participant_structure']}", "",
          "## 4. Coordinates", ""]
    c = summary["coordinates"]
    if c["status"] != "ok":
        L.append(f"Coordinate validation {c['status']}: {c.get('reason')}")
    else:
        v = c["validation"]
        L += [f"- Table `{c['table']}`, x=`{c['x_column']}`, y=`{c['y_column']}`; dimension source: {c['dimension_source']}",
              f"- Convention as declared: {v['convention']}; bounds mode: {v['bounds_mode']}",
              f"- Status counts: {v['status_counts']}", f"- Reason counts: {v['reason_counts']}",
              f"- Swap diagnostic: {v['swap_diagnostic']}"]
        L += [f"- {h}" for h in c["hints"]]
        if c["examples"]:
            L += ["", "Flagged examples (row positions, 0-based):", ""]
            L += _md_table(["row", "x", "y", "status", "reasons"], [[e["row_position"], e["x"], e["y"], e["status"], e["reasons"]] for e in c["examples"]])
    L += ["", "## 5. Fixation order, duration, image dimensions, key duplicates", "",
          f"- Fixation order: {summary['fixation_order']}", f"- Duration: {summary['duration']}",
          f"- Image dimensions: {summary['image_dimensions']}", f"- Key duplicates: {summary['key_duplicates']}",
          "", "## 6. Unresolved questions", ""]
    L += [f"- {q}" for q in summary["unresolved_questions"]] or ["- none detected automatically (manual review still required)"]
    return "\n".join(L) + "\n"


def run_inspection(
    config_path: str | Path,
    *,
    root_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Load config and data, inspect, optionally write JSON + Markdown reports."""
    config = load_config(config_path)
    tables = load_dataset(config, root_dir)
    summary = build_inspection_summary(config, tables)
    if output_dir is not None:
        out = ensure_dir(output_dir)
        save_json(summary, out / "dataset_inspection_summary.json")
        (out / "dataset_inspection_report.md").write_text(render_markdown_report(summary), encoding="utf-8")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect COCO-FreeView files described by a config.")
    parser.add_argument("--config", default="configs/dataset_config.yaml")
    parser.add_argument("--root-dir", default=None)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args(argv)
    summary = run_inspection(args.config, root_dir=args.root_dir, output_dir=args.output_dir)
    print(render_markdown_report(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
