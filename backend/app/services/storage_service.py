
"""Local file + JSON storage. Replace this class to move to Blob + database."""

import json
import os
import re
import shutil
import time
from pathlib import Path
from typing import Iterator

from .. import config


_ANALYSIS_ID_PATTERN = re.compile(r"[0-9a-f]{32}")


class LocalStorage:
    def __init__(self, root: Path):
        self.root = Path(root)

    def folder(self, analysis_id: str) -> Path:
        if not _ANALYSIS_ID_PATTERN.fullmatch(analysis_id):
            raise KeyError(analysis_id)

        return self.root / analysis_id

    def prune(self, keep: int) -> None:
        """Delete the oldest analysis folders so that at most keep remain."""
        if not self.root.is_dir():
            return

        folders = [
            path
            for path in self.root.iterdir()
            if path.is_dir()
            and _ANALYSIS_ID_PATTERN.fullmatch(path.name)
        ]

        folders.sort(
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )

        for old_folder in folders[keep:]:
            shutil.rmtree(old_folder, ignore_errors=True)

    def save_file(
        self,
        analysis_id: str,
        name: str,
        content: bytes,
    ) -> None:
        """Save an uploaded or generated file inside its analysis folder."""
        folder = self.folder(analysis_id)
        folder.mkdir(parents=True, exist_ok=True)

        safe_name = Path(name).name
        (folder / safe_name).write_bytes(content)

    def save(self, record: dict) -> None:
        """Atomically save analysis metadata as JSON."""
        folder = self.folder(record["analysis_id"])
        folder.mkdir(parents=True, exist_ok=True)

        temp_path = folder / "metadata.json.tmp"
        final_path = folder / "metadata.json"

        temp_path.write_text(
            json.dumps(record, indent=2),
            encoding="utf-8",
        )

        os.replace(temp_path, final_path)

    def load(self, analysis_id: str) -> dict:
        """Load analysis metadata."""
        path = self.folder(analysis_id) / "metadata.json"

        if not path.is_file():
            raise KeyError(analysis_id)

        return json.loads(path.read_text(encoding="utf-8"))

    def touch_heartbeat(self, analysis_id: str) -> None:
        """Update the heartbeat timestamp for a running analysis."""
        folder = self.folder(analysis_id)
        folder.mkdir(parents=True, exist_ok=True)

        heartbeat_path = folder / "heartbeat"
        heartbeat_path.touch(exist_ok=True)

        current_time = time.time()
        os.utime(
            heartbeat_path,
            (current_time, current_time),
        )

    def heartbeat_age(self, analysis_id: str) -> float | None:
        """
        Return the number of seconds since the last heartbeat.

        Older analyses without a heartbeat file fall back to metadata.json's
        modification time.
        """
        folder = self.folder(analysis_id)
        heartbeat_path = folder / "heartbeat"

        if heartbeat_path.is_file():
            timestamp = heartbeat_path.stat().st_mtime
        else:
            metadata_path = folder / "metadata.json"

            if not metadata_path.is_file():
                return None

            timestamp = metadata_path.stat().st_mtime

        return max(0.0, time.time() - timestamp)

    def iter_processing(
        self,
    ) -> Iterator[tuple[dict, float | None]]:
        """
        Iterate over processing analyses and their heartbeat ages.

        Invalid folders and unreadable metadata files are skipped so that
        one damaged record does not prevent recovery of other analyses.
        """
        if not self.root.is_dir():
            return

        for folder in self.root.iterdir():
            if (
                not folder.is_dir()
                or not _ANALYSIS_ID_PATTERN.fullmatch(folder.name)
            ):
                continue

            metadata_path = folder / "metadata.json"

            if not metadata_path.is_file():
                continue

            try:
                record = json.loads(
                    metadata_path.read_text(encoding="utf-8")
                )

                if record.get("status") != "processing":
                    continue

                age = self.heartbeat_age(folder.name)

                yield record, age

            except (
                OSError,
                ValueError,
                TypeError,
                KeyError,
            ):
                continue

    def file_path(
        self,
        analysis_id: str,
        name: str,
    ) -> Path:
        """
        Resolve only files explicitly referenced by this analysis metadata.

        Include additional_maps as well as the original image, main feature
        maps, saliency map and optional fixation map.
        """
        record = self.load(analysis_id)

        allowed = {
            record.get("stored_image"),
            record.get("saliency_map"),
            record.get("virtual_gaze_map"),
            record.get("fixation_map"),
            *record.get("feature_maps", {}).values(),
            *record.get("additional_maps", {}).values(),
            *(
                variant.get("map")
                for variant in record.get(
                    "virtual_gaze_variants", {}
                ).values()
                if isinstance(variant, dict)
            ),
        }

        safe_name = Path(name).name

        if name != safe_name or safe_name not in allowed:
            raise KeyError(name)

        path = self.folder(analysis_id) / safe_name

        if not path.is_file():
            raise KeyError(name)

        return path


def get_storage() -> LocalStorage:
    return LocalStorage(config.STORAGE_DIR)
