"""Configuration parsing and tabular file loading for COCO-FreeView.

Nothing here assumes the real dataset schema. The configuration maps *logical
keys* (``image_id``, ``fixation_x`` ...) to whatever columns the actual files
use; unmapped keys stay unavailable and are never substituted by other columns.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd
import yaml

from src.utils.logging_utils import get_logger

logger = get_logger(__name__)

LOGICAL_KEYS: tuple[str, ...] = (
    "image_id",
    "participant_id",
    "fixation_x",
    "fixation_y",
    "fixation_order",
    "duration",
    "image_width",
    "image_height",
)
COORDINATE_KEYS: tuple[str, ...] = ("fixation_x", "fixation_y")
SUPPORTED_EXTENSIONS: tuple[str, ...] = (".csv", ".tsv", ".parquet", ".feather", ".json", ".jsonl", ".xlsx")
VALID_FILE_ROLES: tuple[str, ...] = ("fixations", "image_metadata", "participant_metadata", "other")


class DatasetConfigError(ValueError):
    """The dataset configuration is malformed or inconsistent."""


class UnsupportedFormatError(ValueError):
    """The file format or structure is not supported by the loader."""


@dataclass(frozen=True)
class FileSpec:
    """One physical dataset file."""

    alias: str
    path: str | None
    role: str | None = None
    format: str | None = None
    read_options: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ColumnRef:
    """A reference to a column, optionally pinned to a file alias."""

    logical_key: str
    column: str
    file: str | None = None


@dataclass
class DatasetConfig:
    """Parsed dataset configuration.

    ``column_mapping[key]`` is a (possibly empty) list of :class:`ColumnRef`.
    An empty list means the logical key is unavailable. With several entries,
    all describe the same logical key in different tables; the first is primary.
    """

    root_dir: str | None
    files: list[FileSpec]
    column_mapping: dict[str, list[ColumnRef]]
    coordinate_convention: dict[str, Any]
    inspection: dict[str, Any]

    def file_aliases(self) -> list[str]:
        return [f.alias for f in self.files]


# --------------------------------------------------------------------------- #
# Configuration parsing
# --------------------------------------------------------------------------- #
def _parse_single_ref(key: str, value: Any, aliases: set[str]) -> ColumnRef | None:
    if value is None:
        return None
    if isinstance(value, str):
        if not value.strip():
            raise DatasetConfigError(f"column_mapping.{key}: empty column name")
        return ColumnRef(key, value, None)
    if isinstance(value, Mapping):
        extra = set(value) - {"file", "column"}
        if extra:
            raise DatasetConfigError(f"column_mapping.{key}: unrecognized sub-keys {sorted(extra)}")
        column, file = value.get("column"), value.get("file")
        if column is None:
            return None
        if not isinstance(column, str) or not column.strip():
            raise DatasetConfigError(f"column_mapping.{key}: 'column' must be a non-empty string or null")
        if file is not None and file not in aliases:
            raise DatasetConfigError(
                f"column_mapping.{key}: file alias {file!r} is not declared in dataset.files "
                f"(declared: {sorted(aliases)})"
            )
        return ColumnRef(key, column, file)
    raise DatasetConfigError(f"column_mapping.{key}: unsupported value type {type(value).__name__}")


def _parse_column_refs(key: str, value: Any, aliases: set[str]) -> list[ColumnRef]:
    if isinstance(value, (list, tuple)):
        refs = [r for r in (_parse_single_ref(key, v, aliases) for v in value) if r is not None]
        if len(refs) > 1:
            if any(r.file is None for r in refs):
                raise DatasetConfigError(f"column_mapping.{key}: every entry needs an explicit 'file' when several are listed")
            files = [r.file for r in refs]
            if len(set(files)) != len(files):
                raise DatasetConfigError(f"column_mapping.{key}: more than one entry for the same file")
        return refs
    ref = _parse_single_ref(key, value, aliases)
    return [ref] if ref is not None else []


def parse_config(raw: Mapping[str, Any]) -> DatasetConfig:
    """Validate a raw configuration mapping and return a :class:`DatasetConfig`."""
    if not isinstance(raw, Mapping):
        raise DatasetConfigError("Configuration root must be a mapping")
    dataset = raw.get("dataset") or {}
    files: list[FileSpec] = []
    seen: set[str] = set()
    for i, entry in enumerate(dataset.get("files") or []):
        if not isinstance(entry, Mapping):
            raise DatasetConfigError(f"dataset.files[{i}] must be a mapping")
        alias = entry.get("alias")
        if not isinstance(alias, str) or not alias:
            raise DatasetConfigError(f"dataset.files[{i}] needs a non-empty string 'alias'")
        if alias in seen:
            raise DatasetConfigError(f"Duplicate file alias {alias!r}")
        seen.add(alias)
        role = entry.get("role")
        if role is not None and role not in VALID_FILE_ROLES:
            raise DatasetConfigError(f"dataset.files[{i}].role {role!r} not in {VALID_FILE_ROLES}")
        files.append(
            FileSpec(
                alias=alias,
                path=entry.get("path"),
                role=role,
                format=entry.get("format"),
                read_options=dict(entry.get("read_options") or {}),
            )
        )

    mapping_raw = raw.get("column_mapping") or {}
    unknown = set(mapping_raw) - set(LOGICAL_KEYS)
    if unknown:
        raise DatasetConfigError(
            f"Unrecognized logical keys in column_mapping: {sorted(unknown)}. Valid keys: {list(LOGICAL_KEYS)}"
        )
    mapping = {key: _parse_column_refs(key, mapping_raw.get(key), seen) for key in LOGICAL_KEYS}

    return DatasetConfig(
        root_dir=dataset.get("root_dir"),
        files=files,
        column_mapping=mapping,
        coordinate_convention=dict(raw.get("coordinate_convention") or {}),
        inspection=dict(raw.get("inspection") or {}),
    )


def load_config(path: str | Path) -> DatasetConfig:
    """Read a YAML configuration file."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Configuration file not found: {p}")
    with open(p, "r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    return parse_config(raw if raw is not None else {})


# --------------------------------------------------------------------------- #
# File reading
# --------------------------------------------------------------------------- #
def _read_json(path: Path, read_options: dict[str, Any]) -> pd.DataFrame:
    opts = dict(read_options)
    record_path = opts.pop("record_path", None)
    if opts:
        raise UnsupportedFormatError(f"Unsupported JSON read_options: {sorted(opts)} (only 'record_path' is supported)")
    with open(path, "r", encoding="utf-8") as handle:
        obj = json.load(handle)
    if record_path:
        for part in str(record_path).split("."):
            if not isinstance(obj, dict) or part not in obj:
                raise UnsupportedFormatError(f"record_path {record_path!r} not found in {path.name}")
            obj = obj[part]
    if isinstance(obj, list) and all(isinstance(r, dict) for r in obj):
        return pd.json_normalize(obj) if obj else pd.DataFrame()
    raise UnsupportedFormatError(
        f"{path.name}: JSON is not a list of records. Set read_options.record_path to the list, "
        "or convert the file to a tabular format. The loader does not guess the structure."
    )


def read_table(path: str | Path, fmt: str | None = None, **read_options: Any) -> pd.DataFrame:
    """Read one tabular file. List-like cells are kept as-is (never auto-expanded)."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"File not found: {p}")
    ext = (fmt or p.suffix).lower()
    if ext and not ext.startswith("."):
        ext = "." + ext
    if ext == ".csv":
        return pd.read_csv(p, **read_options)
    if ext == ".tsv":
        opts = dict(read_options)
        opts.setdefault("sep", "\t")
        return pd.read_csv(p, **opts)
    if ext == ".parquet":
        return pd.read_parquet(p, **read_options)
    if ext == ".feather":
        return pd.read_feather(p, **read_options)
    if ext == ".json":
        return _read_json(p, read_options)
    if ext == ".jsonl":
        return pd.read_json(p, lines=True, **read_options)
    if ext == ".xlsx":
        return pd.read_excel(p, **read_options)
    raise UnsupportedFormatError(
        f"Unsupported format {ext!r} for {p.name}. Supported: {list(SUPPORTED_EXTENSIONS)}. "
        "(MATLAB .mat / NumPy .npy files must be converted to a tabular format first.)"
    )


def resolve_file_path(spec: FileSpec, root_dir: str | Path | None) -> Path:
    """Resolve a file spec to a concrete path (relative paths use ``root_dir``)."""
    if not spec.path:
        raise DatasetConfigError(f"File alias {spec.alias!r} has no path configured")
    p = Path(spec.path)
    if p.is_absolute() or root_dir is None:
        return p
    return Path(root_dir) / p


def load_dataset(config: DatasetConfig, root_dir: str | Path | None = None) -> dict[str, pd.DataFrame]:
    """Load every configured file that has a path; return ``{alias: DataFrame}``."""
    root = root_dir if root_dir is not None else config.root_dir
    usable = [f for f in config.files if f.path]
    for spec in config.files:
        if not spec.path:
            logger.warning("Skipping file alias %r: no path configured", spec.alias)
    if not usable:
        raise DatasetConfigError(
            "No dataset file paths configured. Edit configs/dataset_config.yaml (dataset.files[*].path)."
        )
    tables: dict[str, pd.DataFrame] = {}
    for spec in usable:
        path = resolve_file_path(spec, root)
        try:
            tables[spec.alias] = read_table(path, spec.format, **dict(spec.read_options))
        except FileNotFoundError as exc:
            raise FileNotFoundError(f"[alias {spec.alias!r}] {exc}") from exc
        logger.info("Loaded %r: %d rows x %d columns", spec.alias, *tables[spec.alias].shape)
    return tables


# --------------------------------------------------------------------------- #
# Explicit (never automatic) helper for list-valued cells
# --------------------------------------------------------------------------- #
def explode_list_columns(df: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    """Expand parallel list-valued columns into one row per list element.

    This is an *explicit* user action; the loader never calls it. Adds
    ``_source_row`` (positional row of the input) and ``_list_position``
    (position inside the list). Whether list position equals fixation order
    must be confirmed from the dataset documentation, not assumed.

    Raises ``ValueError`` if a cell is not list-like or lengths differ across
    the listed columns within a row. Empty lists yield a single NaN row.
    """
    cols = list(columns)
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"Columns not found: {missing}")
    if not cols:
        raise ValueError("No columns given")

    def _len(v: Any) -> int:
        return len(v) if isinstance(v, (list, tuple, np.ndarray)) else -1

    lengths = df[cols].apply(lambda col: col.map(_len))
    if (lengths.min(axis=1) < 0).any():
        raise ValueError("Some cells in the given columns are not list-like")
    if (lengths.nunique(axis=1) > 1).any():
        raise ValueError("List lengths differ between the given columns within a row")
    tmp = df.copy()
    tmp["_source_row"] = np.arange(len(tmp))
    out = tmp.explode(cols, ignore_index=True)
    out["_list_position"] = out.groupby("_source_row").cumcount()
    return out
