
from pydantic import BaseModel, Field


class AnalyzeRequest(BaseModel):
    analysis_id: str


class AnalysisMetadata(BaseModel):
    analysis_id: str
    original_filename: str
    stored_image: str
    status: str  # uploaded | processing | placeholder | completed | failed
    progress: int = 0
    stage: str | None = None
    is_placeholder: bool = False
    message: str | None = None
    model_version: str | None = None
    feature_maps: dict[str, str | None]
    additional_maps: dict[str, str] = Field(default_factory=dict)
    saliency_map: str | None = None
    virtual_gaze_map: str | None = None
    virtual_fixations: list[dict] = Field(default_factory=list)
    virtual_gaze_variants: dict[str, dict] = Field(default_factory=dict)
    virtual_gaze_method: str | None = None
    virtual_gaze_note: str | None = None
    virtual_duration_method: str | None = None
    ground_truth_available: bool = False
    fixation_map: str | None = None
    created_at: str
    started_at: str | None = None
    stage_started_at: str | None = None
    updated_at: str | None = None
    completed_at: str | None = None
    failed_at: str | None = None
