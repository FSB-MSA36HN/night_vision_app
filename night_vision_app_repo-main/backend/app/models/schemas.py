from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


JobStatus = Literal["queued", "running", "done", "failed"]
MediaType = Literal["image"]


class BoundingBox(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float


class DetectionItem(BaseModel):
    class_name: str
    conf: float
    bbox: BoundingBox
    track_id: int | None = None


class JobAssetMap(BaseModel):
    original: str | None = None
    enhanced: str | None = None
    annotated: str | None = None


class JobSummary(BaseModel):
    total_frames: int | None = None
    processed_frames: int | None = None
    detections_by_class: dict[str, int] = Field(default_factory=dict)


class JobMetadata(BaseModel):
    media_type: MediaType
    filename: str
    content_type: str
    warnings: list[str] = Field(default_factory=list)
    summary: JobSummary = Field(default_factory=JobSummary)
    image_detections: list[DetectionItem] = Field(default_factory=list)


class JobResponse(BaseModel):
    id: str
    status: JobStatus
    media_type: MediaType
    filename: str
    progress: float = 0
    step: str = "queued"
    error: str | None = None
    created_at: datetime
    updated_at: datetime
    assets: JobAssetMap = Field(default_factory=JobAssetMap)
    metadata: JobMetadata | None = None


class JobListResponse(BaseModel):
    jobs: list[JobResponse]


class UploadAcceptedResponse(BaseModel):
    job: JobResponse
    message: str = "Job queued"


class HealthResponse(BaseModel):
    ok: bool
    app_name: str
    configured: dict[str, Any]
