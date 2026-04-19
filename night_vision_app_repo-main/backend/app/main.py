from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import build_router
from app.config import settings
from app.core.jobs import JobManager
from app.orchestrator.pipeline import PipelineProcessor
from app.services.detection import DetectionService
from app.services.enhancement import EnhancementService


enhancement_service = EnhancementService()
detection_service = DetectionService()
processor = PipelineProcessor(enhancement_service=enhancement_service, detection_service=detection_service)
job_manager = JobManager(processor=processor)

app = FastAPI(title=settings.app_name, version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(build_router(job_manager, enhancement_service, detection_service))


@app.get("/")
def root() -> dict[str, str]:
    return {"message": settings.app_name}
