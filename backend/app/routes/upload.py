import io
import uuid
import warnings
from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from PIL import Image

from .. import config
from ..schemas import AnalysisMetadata
from ..services.feature_service import FEATURE_FAMILIES
from ..services.storage_service import LocalStorage, get_storage

router = APIRouter(prefix="/api", tags=["upload"])

FORMATS = {".png": "PNG", ".jpg": "JPEG", ".jpeg": "JPEG"}
MIME = {"PNG": "image/png", "JPEG": "image/jpeg"}


def validate_image(name: str, content_type: str | None, data: bytes) -> str:
    """Return the stored extension, or raise HTTPException."""
    expected = FORMATS.get(Path(name).suffix.lower())
    if expected is None or content_type != MIME[expected]:
        raise HTTPException(415, "Only PNG and JPG/JPEG images are accepted.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as image:
                actual, (width, height) = image.format, image.size
                if width * height > config.MAX_IMAGE_PIXELS:
                    raise HTTPException(413, "Image dimensions are too large.")
                image.load()
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(400, "The file is not a readable image.")
    if actual != expected:
        raise HTTPException(415, "File content does not match its extension.")
    return ".png" if actual == "PNG" else ".jpg"


@router.post("/upload", response_model=AnalysisMetadata, status_code=201)
def upload(file: UploadFile = File(...), storage: LocalStorage = Depends(get_storage)):
    data = file.file.read(config.MAX_UPLOAD_BYTES + 1)
    if len(data) > config.MAX_UPLOAD_BYTES:
        raise HTTPException(413, "File exceeds the 10 MB limit.")
    name = Path((file.filename or "").replace("\\", "/")).name
    extension = validate_image(name, file.content_type, data)
    record = AnalysisMetadata(
        analysis_id=uuid.uuid4().hex,
        original_filename=name,
        stored_image="input" + extension,
        status="uploaded",
        feature_maps={key: None for key in FEATURE_FAMILIES},
        created_at=datetime.now(timezone.utc).isoformat(),
    ).model_dump()
    storage.prune(config.MAX_ANALYSES - 1)
    storage.save_file(record["analysis_id"], record["stored_image"], data)
    storage.save(record)
    return record
