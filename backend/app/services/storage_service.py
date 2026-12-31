"""Local file + JSON storage. Replace this class to move to Blob + database."""
import json
import os
import re
import shutil
from pathlib import Path

from .. import config


class LocalStorage:
    def __init__(self, root: Path):
        self.root = Path(root)

    def folder(self, analysis_id: str) -> Path:
        if not re.fullmatch(r"[0-9a-f]{32}", analysis_id):
            raise KeyError(analysis_id)
        return self.root / analysis_id

    def prune(self, keep: int) -> None:
        """Delete the oldest analysis folders so that at most ``keep`` remain."""
        if not self.root.is_dir():
            return
        folders = [p for p in self.root.iterdir()
                   if p.is_dir() and re.fullmatch(r"[0-9a-f]{32}", p.name)]
        folders.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        for old in folders[keep:]:
            shutil.rmtree(old, ignore_errors=True)

    def save_file(self, analysis_id: str, name: str, content: bytes) -> None:
        folder = self.folder(analysis_id)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / Path(name).name).write_bytes(content)

    def save(self, record: dict) -> None:
        folder = self.folder(record["analysis_id"])
        temp = folder / "metadata.json.tmp"
        temp.write_text(json.dumps(record, indent=2), encoding="utf-8")
        os.replace(temp, folder / "metadata.json")

    def load(self, analysis_id: str) -> dict:
        path = self.folder(analysis_id) / "metadata.json"
        if not path.is_file():
            raise KeyError(analysis_id)
        return json.loads(path.read_text(encoding="utf-8"))

    def file_path(self, analysis_id: str, name: str) -> Path:
        """Resolve only files explicitly referenced by this analysis metadata.

        Include additional_maps as well as the original image, main feature maps,
        saliency map and optional fixation map. This is what allows the detailed
        visualization cards to display and download their generated PNGs.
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
                for variant in record.get("virtual_gaze_variants", {}).values()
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
