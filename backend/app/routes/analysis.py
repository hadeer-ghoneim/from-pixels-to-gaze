import logging
import shutil
import threading

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import FileResponse
from pathlib import Path

from ..schemas import AnalysisMetadata, AnalyzeRequest
from ..services.feature_service import extract_feature_maps, extract_detailed_visualizations
from ..services.saliency_service import predict_saliency
from ..services.virtual_gaze_service import create_virtual_gaze
from ..services.preprocessing_service import prepare_research_input
from ..services.ground_truth_service import create_ground_truth_overlay
from ..services.storage_service import LocalStorage, get_storage

router = APIRouter(prefix="/api", tags=["analysis"])
logger = logging.getLogger(__name__)
# One analysis at a time: each needs ~700 MB and pyplot is not thread-safe.
_analysis_lock = threading.Lock()


def _load(storage: LocalStorage, analysis_id: str) -> dict:
    try:
        return storage.load(analysis_id)
    except KeyError:
        raise HTTPException(404, "Analysis not found.")


@router.post("/analyze", response_model=AnalysisMetadata)
def analyze(request: AnalyzeRequest, storage: LocalStorage = Depends(get_storage)):
    if not _analysis_lock.acquire(blocking=False):
        raise HTTPException(503, "Another image is being analyzed. Please try again in a few minutes.")
    try:
        return _run_analysis(request, storage)
    finally:
        _analysis_lock.release()


def _run_analysis(request: AnalyzeRequest, storage: LocalStorage) -> dict:
    record = _load(storage, request.analysis_id)
    folder = storage.folder(record["analysis_id"])
    image = folder / record["stored_image"]
    try:
        research_image = prepare_research_input(image, folder)
        feature_maps = extract_feature_maps(research_image, folder)
        saliency, version = predict_saliency(research_image, folder)
        virtual_gaze = create_virtual_gaze(
            research_image, folder, folder / "integrated_saliency_raw.npy"
        )
        additional_maps = extract_detailed_visualizations(research_image, folder)
        additional_maps["Feature-only saliency (no center prior)"] = "feature_only_saliency.png"
        human_fixation_overlay = create_ground_truth_overlay(
            image, record["original_filename"], folder,
            project_root=Path(__file__).resolve().parents[3],
        )
        record.update(
            status="completed",
            is_placeholder=False,
            message="Image was aspect-preservingly letterboxed to 1680x1050, then analyzed with equal-weight feature integration plus a fixed 15% Gaussian center prior. The prior is not fitted to human fixation labels.",
            feature_maps=feature_maps,
            additional_maps=additional_maps,
            saliency_map=saliency,
            virtual_gaze_map=virtual_gaze["virtual_gaze_map"],
            virtual_fixations=virtual_gaze["virtual_fixations"],
            virtual_gaze_variants=virtual_gaze.get("virtual_gaze_variants", {}),
            virtual_gaze_method=virtual_gaze["virtual_gaze_method"],
            virtual_gaze_note=virtual_gaze["virtual_gaze_note"],
            virtual_duration_method=virtual_gaze["virtual_duration_method"],
            model_version=version,
            ground_truth_available=human_fixation_overlay is not None,
            fixation_map=human_fixation_overlay,
        )
    except Exception as exc:
        logger.exception("Analysis %s failed", record["analysis_id"])
        record.update(
            status="failed",
            is_placeholder=False,
            message="Analysis failed. Please try a different image.",
        )
        storage.save(record)
        raise HTTPException(500, record["message"]) from exc
    finally:
        # Intermediate arrays are never served; drop them to save disk space.
        shutil.rmtree(folder / "research_features", ignore_errors=True)
        for array in folder.glob("*.npy"):
            array.unlink(missing_ok=True)
    storage.save(record)
    return record


@router.get("/results/{analysis_id}", response_model=AnalysisMetadata)
def results(analysis_id: str, storage: LocalStorage = Depends(get_storage)):
    return _load(storage, analysis_id)


@router.get("/results/{analysis_id}/files/{name}")
def result_file(
    analysis_id: str,
    name: str,
    download: bool = Query(False, description="Download the image instead of displaying it inline."),
    storage: LocalStorage = Depends(get_storage),
):
    try:
        path = storage.file_path(analysis_id, name)
    except KeyError:
        raise HTTPException(404, "File not found.")

    media_type = "image/png" if path.suffix.lower() == ".png" else None
    return FileResponse(
        path,
        media_type=media_type,
        filename=path.name,
        content_disposition_type="attachment" if download else "inline",
    )
