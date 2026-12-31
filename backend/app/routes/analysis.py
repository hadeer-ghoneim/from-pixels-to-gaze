
import logging
import shutil
import threading
import time
from datetime import datetime, timezone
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

# One analysis at a time in this application process.
_analysis_lock = threading.Lock()

HEARTBEAT_INTERVAL_SECONDS = 30
STALE_ANALYSIS_SECONDS = 20 * 60


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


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
        stage_started_at=_now(),
        updated_at=_now(),
    )
    storage.save(record)


def _run_stage(stage: str, function, *args, **kwargs):
    """Run a pipeline stage and log its execution time."""
    started = time.monotonic()
    logger.info("Stage started: %s", stage)

    try:
        result = function(*args, **kwargs)
    except Exception:
        elapsed = time.monotonic() - started
        logger.exception(
            "Stage failed: %s (%.2f seconds)",
            stage,
            elapsed,
        )
        raise

    elapsed = time.monotonic() - started
    logger.info(
        "Stage completed: %s (%.2f seconds)",
        stage,
        elapsed,
    )

    return result


def _heartbeat_loop(
    analysis_id: str,
    storage: LocalStorage,
    stop_event: threading.Event,
) -> None:
    """Update the heartbeat during long-running analysis stages."""
    while not stop_event.wait(HEARTBEAT_INTERVAL_SECONDS):
        try:
            storage.touch_heartbeat(analysis_id)
        except Exception:
            logger.exception(
                "Could not update heartbeat for analysis %s",
                analysis_id,
            )


def _recover_stale_analysis(
    record: dict,
    storage: LocalStorage,
    age_seconds: float,
) -> dict:
    """Mark an abandoned analysis as interrupted."""
    record.update(
        status="failed",
        stage="Interrupted",
        message=(
            "The analysis stopped responding and was marked as interrupted. "
            "Please submit the image again."
        ),
        failed_at=_now(),
        updated_at=_now(),
    )

    storage.save(record)

    logger.warning(
        "Marked stale analysis %s as failed; "
        "last heartbeat %.1f minutes ago",
        record["analysis_id"],
        age_seconds / 60,
    )

    return record


def recover_stale_analyses(
    storage: LocalStorage,
    max_age_seconds: int = STALE_ANALYSIS_SECONDS,
) -> int:
    """Recover processing records with expired heartbeats."""
    recovered = 0

    for record, age in storage.iter_processing():
        if age is None or age <= max_age_seconds:
            continue

        try:
            _recover_stale_analysis(record, storage, age)
            recovered += 1
        except Exception:
            logger.exception(
                "Could not recover stale analysis %s",
                record.get("analysis_id"),
            )

    if recovered:
        logger.warning(
            "Recovered %d stale analysis record(s)",
            recovered,
        )

    return recovered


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
        age = storage.heartbeat_age(request.analysis_id)

        if age is not None and age > STALE_ANALYSIS_SECONDS:
            record = _recover_stale_analysis(record, storage, age)
        else:
            raise HTTPException(
                409,
                "This analysis is already running.",
            )

    if not _analysis_lock.acquire(blocking=False):
        raise HTTPException(
            503,
            "Another image is being analyzed. "
            "Please try again in a few minutes.",
        )

    try:
        record.update(
            status="processing",
            progress=0,
            stage="Queued",
            message="Analysis has been queued.",
            started_at=_now(),
            stage_started_at=_now(),
            updated_at=_now(),
        )

        storage.save(record)
        storage.touch_heartbeat(request.analysis_id)

        background_tasks.add_task(
            _run_analysis,
            request.analysis_id,
            storage,
        )

        return record

    except Exception:
        _analysis_lock.release()
        raise


def _run_analysis(
    analysis_id: str,
    storage: LocalStorage,
) -> None:
    record = None
    folder = None

    stop_heartbeat = threading.Event()

    heartbeat_thread = threading.Thread(
        target=_heartbeat_loop,
        args=(analysis_id, storage, stop_heartbeat),
        name=f"analysis-heartbeat-{analysis_id[:8]}",
        daemon=True,
    )

    try:
        record = storage.load(analysis_id)
        folder = storage.folder(analysis_id)
        image = folder / record["stored_image"]

        storage.touch_heartbeat(analysis_id)
        heartbeat_thread.start()

        logger.info("Analysis started: %s", analysis_id)

        _update_progress(
            record,
            storage,
            0,
            "Preparing analysis",
        )

        research_image = _run_stage(
            "Preprocessing",
            prepare_research_input,
            image,
            folder,
        )

        _update_progress(
            record,
            storage,
            10,
            "Preprocessing complete",
        )

        feature_maps = _run_stage(
            "Feature extraction",
            extract_feature_maps,
            research_image,
            folder,
        )

        _update_progress(
            record,
            storage,
            50,
            "Feature extraction complete",
        )

        saliency, version = _run_stage(
            "Saliency prediction",
            predict_saliency,
            research_image,
            folder,
        )

        _update_progress(
            record,
            storage,
            65,
            "Saliency map generated",
        )

        virtual_gaze = _run_stage(
            "Virtual gaze generation",
            create_virtual_gaze,
            research_image,
            folder,
            folder / "integrated_saliency_raw.npy",
        )

        _update_progress(
            record,
            storage,
            80,
            "Virtual gaze generated",
        )

        additional_maps = _run_stage(
            "Detailed visualizations",
            extract_detailed_visualizations,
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

        human_fixation_overlay = _run_stage(
            "Ground-truth comparison",
            create_ground_truth_overlay,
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
            completed_at=_now(),
            updated_at=_now(),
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
                "virtual_gaze_variants",
                {},
            ),
            virtual_gaze_method=virtual_gaze["virtual_gaze_method"],
            virtual_gaze_note=virtual_gaze["virtual_gaze_note"],
            virtual_duration_method=virtual_gaze[
                "virtual_duration_method"
            ],
            model_version=version,
            ground_truth_available=(
                human_fixation_overlay is not None
            ),
            fixation_map=human_fixation_overlay,
        )

        logger.info(
            "Analysis completed successfully: %s",
            analysis_id,
        )

    except Exception:
        logger.exception(
            "Analysis %s failed",
            analysis_id,
        )

        if record is not None:
            record.update(
                status="failed",
                stage="Failed",
                failed_at=_now(),
                updated_at=_now(),
                message=(
                    "Analysis failed. Please try a different image."
                ),
            )

    finally:
        stop_heartbeat.set()

        if heartbeat_thread.is_alive():
            heartbeat_thread.join(timeout=2)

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
    record = _load(storage, analysis_id)

    if record["status"] == "processing":
        age = storage.heartbeat_age(analysis_id)

        if age is not None and age > STALE_ANALYSIS_SECONDS:
            record = _recover_stale_analysis(
                record,
                storage,
                age,
            )

    return record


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

    if filename in {"metadata.json", "metadata.json.tmp"}:
        raise HTTPException(404, "File not found.")

    path = (folder / filename).resolve()

    if folder.resolve() not in path.parents or not path.is_file():
        raise HTTPException(404, "File not found.")

    return FileResponse(
        path,
        filename=path.name if download else None,
    )
