import os
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
# App Service's /home directory is persistent across restarts when
# WEBSITES_ENABLE_APP_SERVICE_STORAGE is enabled. Local development keeps
# using the repository's ignored backend/storage directory.
_default_storage = (
    Path("/home/data/analyses")
    if os.getenv("WEBSITE_INSTANCE_ID") or os.getenv("WEBSITE_SITE_NAME")
    else BACKEND_DIR / "storage" / "analyses"
)
STORAGE_DIR = Path(os.getenv("APP_STORAGE_DIR", str(_default_storage)))
# Oldest analyses beyond this number are deleted (B1 has limited disk).
MAX_ANALYSES = max(1, int(os.getenv("MAX_ANALYSES", "20")))
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 25_000_000
