import logging
import shutil
import threading
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from fastapi.responses import FileResponse

from ..schemas import AnalysisMetadata, AnalyzeRequest
from ..services.feature_service import (
    extract_feature_maps,
    extract_detailed_visualizations,
)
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


def _update_progress(
    record: dict,
    storage: LocalStorage,
    progress: int,
    stage: str,
) -> None:
    record.update(
        status="processing",
        progress=progress,
        stage=stage,
    )
    storage.save(record)


@router.post("/analyze", response_model=AnalysisMetadata)
def analyze(
    request: AnalyzeRequest,
    background_tasks: BackgroundTasks,
    storage: LocalStorage = Depends(get_storage),
):
    record = _load(storage, request.analysis_id)

    if record["status"] == "completed":
        return record

    if record["status"] == "processing":
        raise HTTPException(409, "This analysis is already running.")

    if not _analysis_lock.acquire(blocking=False):
        raise HTTPException(
            503,
            "Another image is being analyzed. Please try again in a few minutes.",
        )

    try:
        record.update(
            status="processing",
            progress=0,
            stage="Queued",
            message="Analysis has been queued.",
        )
        storage.save(record)

        background_tasks.add_task(
            _run_analysis,
            request.analysis_id,
            storage,
        )

        return record

    except Exception:
        _analysis_lock.release()
        raise


def _run_analysis(analysis_id: str, storage: LocalStorage) -> None:
    record = None
    folder = None

    try:
        record = storage.load(analysis_id)
        folder = storage.folder(analysis_id)
        image = folder / record["stored_image"]

        _update_progress(record, storage, 0, "Preparing analysis")

        research_image = prepare_research_input(image, folder)
        _update_progress(record, storage, 10, "Preprocessing complete")

        feature_maps = extract_feature_maps(research_image, folder)
        _update_progress(record, storage, 50, "Feature extraction complete")

        saliency, version = predict_saliency(research_image, folder)
        _update_progress(record, storage, 65, "Saliency map generated")

        virtual_gaze = create_virtual_gaze(
            research_image,
            folder,
            folder / "integrated_saliency_raw.npy",
        )
        _update_progress(record, storage, 80, "Virtual gaze generated")

        additional_maps = extract_detailed_visualizations(
            research_image,
            folder,
        )
        additional_maps[
            "Feature-only saliency (no center prior)"
        ] = "feature_only_saliency.png"

        _update_progress(
            record,
            storage,
            90,
            "Detailed visualizations complete",
        )

        human_fixation_overlay = create_ground_truth_overlay(
            image,
            record["original_filename"],
            folder,
            project_root=Path(__file__).resolve().parents[3],
        )

        _update_progress(
            record,
            storage,
            95,
            "Ground-truth comparison complete",
        )

        record.update(
            status="completed",
            progress=100,
            stage="Completed",
            is_placeholder=False,
            message=(
                "Image was aspect-preservingly letterboxed to 1680x1050, "
                "then analyzed with equal-weight feature integration plus "
                "a fixed 15% Gaussian center prior. The prior is not fitted "
                "to human fixation labels."
            ),
            feature_maps=feature_maps,
            additional_maps=additional_maps,
            saliency_map=saliency,
            virtual_gaze_map=virtual_gaze["virtual_gaze_map"],
            virtual_fixations=virtual_gaze["virtual_fixations"],
            virtual_gaze_variants=virtual_gaze.get(
                "virtual_gaze_variants", {}
            ),
            virtual_gaze_method=virtual_gaze["virtual_gaze_method"],
            virtual_gaze_note=virtual_gaze["virtual_gaze_note"],
            virtual_duration_method=virtual_gaze["virtual_duration_method"],
            model_version=version,
            ground_truth_available=human_fixation_overlay is not None,
            fixation_map=human_fixation_overlay,
        )

    except Exception:
        logger.exception("Analysis %s failed", analysis_id)

        if record is not None:
            record.update(
                status="failed",
                stage="Failed",
                message="Analysis failed. Please try a different image.",
            )

    finally:
        if folder is not None:
            shutil.rmtree(
                folder / "research_features",
                ignore_errors=True,
            )

            for array in folder.glob("*.npy"):
                array.unlink(missing_ok=True)

        if record is not None:
            try:
                storage.save(record)
            except Exception:
                logger.exception(
                    "Could not save final metadata for analysis %s",
                    analysis_id,
                )

        _analysis_lock.release()


@router.get("/results/{analysis_id}", response_model=AnalysisMetadata)
def get_results(
    analysis_id: str,
    storage: LocalStorage = Depends(get_storage),
):
    return _load(storage, analysis_id)


# Keep the old route and support the results-prefixed route used by the frontend.
@router.get("/results/{analysis_id}/files/{filename}")
@router.get("/files/{analysis_id}/{filename}")
def get_file(
    analysis_id: str,
    filename: str,
    download: bool = False,
    storage: LocalStorage = Depends(get_storage),
):
    _load(storage, analysis_id)
    folder = storage.folder(analysis_id)

    # Metadata is available only through the results API.
    if filename in {"metadata.json", "metadata.json.tmp"}:
        raise HTTPException(404, "File not found.")

    path = (folder / filename).resolve()

    # Prevent path traversal and reject missing files.
    if folder.resolve() not in path.parents or not path.is_file():
        raise HTTPException(404, "File not found.")

    return FileResponse(
        path,
        filename=path.name if download else None,
    )