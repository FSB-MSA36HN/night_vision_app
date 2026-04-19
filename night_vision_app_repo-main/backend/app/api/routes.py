from __future__ import annotations

import mimetypes
from pathlib import Path

import cv2
import numpy as np
from fastapi import APIRouter, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse

from app.config import settings
from app.core.jobs import JobManager
from app.core.storage import storage_manager
from app.services.detection import DetectionService
from app.services.enhancement import EnhancementService
from app.models.schemas import HealthResponse, JobListResponse, JobResponse, UploadAcceptedResponse


def build_router(
    job_manager: JobManager,
    enhancement_service: EnhancementService,
    detection_service: DetectionService,
) -> APIRouter:
    router = APIRouter(prefix="/api")

    @router.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(
            ok=True,
            app_name=settings.app_name,
            configured={
                "enhancement_method": settings.enhancement_method,
                "clahe_clip_limit": settings.clahe_clip_limit,
                "clahe_tile_grid_size": settings.clahe_tile_grid_size,
                "clahe_gamma": settings.clahe_gamma,
                "clahe_tophat_kernel": settings.clahe_tophat_kernel,
                "yolo_weights": settings.yolo_weights,
                "yolo_device": settings.yolo_device,
                "asset_dir": str(settings.asset_dir),
                "stream_max_width": settings.stream_max_width,
                "stream_max_height": settings.stream_max_height,
                "stream_jpeg_quality": settings.stream_jpeg_quality,
                "stream_target_fps": settings.stream_target_fps,
            },
        )

    @router.get("/jobs", response_model=JobListResponse)
    def list_jobs() -> JobListResponse:
        return JobListResponse(jobs=[job.to_response() for job in job_manager.list()])

    @router.post("/jobs", response_model=UploadAcceptedResponse)
    async def create_job(file: UploadFile = File(...)) -> UploadAcceptedResponse:
        data = await file.read()
        size_mb = len(data) / (1024 * 1024)
        if size_mb > settings.max_upload_mb:
            raise HTTPException(status_code=413, detail=f"File too large. Limit is {settings.max_upload_mb} MB.")

        filename = Path(file.filename or "upload.bin").name
        content_type = file.content_type or mimetypes.guess_type(filename)[0] or "application/octet-stream"
        media_type = _infer_media_type(filename, content_type)
        job_id = job_manager.next_job_id()
        upload_path = storage_manager.save_upload_bytes(job_id, filename, data)
        job = job_manager.create_job(
            media_type=media_type,
            filename=filename,
            content_type=content_type,
            upload_path=upload_path,
            job_id=job_id,
        )
        return UploadAcceptedResponse(job=job.to_response())

    @router.get("/jobs/{job_id}", response_model=JobResponse)
    def get_job(job_id: str) -> JobResponse:
        job = job_manager.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        return job.to_response()

    @router.get("/jobs/{job_id}/assets/{asset_name}")
    def get_asset(job_id: str, asset_name: str):
        job = job_manager.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")

        if asset_name == "original":
            file_path = job.upload_path
        elif asset_name == "enhanced":
            file_path = _resolve_asset_path(job_id, "enhanced")
        elif asset_name == "annotated":
            file_path = _resolve_asset_path(job_id, "annotated")
        else:
            raise HTTPException(status_code=404, detail="Asset not found")

        if not file_path.exists():
            raise HTTPException(status_code=404, detail="Asset not ready")
        media_type = mimetypes.guess_type(file_path.name)[0] or "application/octet-stream"
        return FileResponse(file_path, media_type=media_type, filename=file_path.name)

    @router.websocket("/stream/ws")
    async def stream_websocket(websocket: WebSocket) -> None:
        await websocket.accept()
        frame_index = 0
        enhancement_active = False
        bright_streak = 0
        try:
            while True:
                payload = await websocket.receive_bytes()
                frame = _decode_frame(payload)
                frame = _resize_with_cap(frame, settings.stream_max_width, settings.stream_max_height)
                brightness = _frame_brightness(frame)
                enter_dark_threshold = settings.dark_frame_threshold
                exit_dark_threshold = settings.dark_frame_threshold + settings.stream_dark_hysteresis

                if brightness <= enter_dark_threshold:
                    enhancement_active = True
                    bright_streak = 0
                elif enhancement_active and brightness <= exit_dark_threshold:
                    bright_streak = 0
                elif enhancement_active:
                    bright_streak += 1
                    if bright_streak >= settings.stream_dark_hold_frames:
                        enhancement_active = False
                        bright_streak = 0

                should_enhance = enhancement_active and (frame_index % settings.stream_enhance_every_n_frames == 0)
                try:
                    processed = enhancement_service.enhance_frame(frame) if should_enhance else frame
                except Exception:
                    processed = frame
                annotated, _ = detection_service.detect_image(processed)
                await websocket.send_bytes(_encode_jpeg(annotated, settings.stream_jpeg_quality))
                frame_index += 1
        except WebSocketDisconnect:
            return

    return router


def _infer_media_type(filename: str, content_type: str) -> str:
    suffix = Path(filename).suffix.lower()
    if content_type.startswith("image/") or suffix in {".png", ".jpg", ".jpeg", ".bmp", ".webp"}:
        return "image"
    if content_type.startswith("video/") or suffix in {".mp4", ".mov", ".avi", ".mkv"}:
        raise HTTPException(status_code=400, detail="Batch jobs only support image uploads. Use Video realtime for videos.")
    raise HTTPException(status_code=400, detail="Only image uploads are supported for batch jobs.")


def _resolve_asset_path(job_id: str, asset_name: str) -> Path:
    target_dir = settings.artifact_dir / job_id / asset_name
    files = sorted(target_dir.iterdir()) if target_dir.exists() else []
    if not files:
        raise HTTPException(status_code=404, detail="Asset not ready")
    return files[0]


def _decode_frame(payload: bytes):
    array = np.frombuffer(payload, dtype=np.uint8)
    frame = cv2.imdecode(array, cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("Could not decode streamed frame.")
    return frame


def _encode_jpeg(frame, quality: int) -> bytes:
    ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise ValueError("Could not encode streamed frame.")
    return encoded.tobytes()


def _resize_with_cap(frame, max_width: int, max_height: int):
    height, width = frame.shape[:2]
    scale = min(max_width / width, max_height / height, 1.0)
    if scale >= 1.0:
        return frame
    return cv2.resize(frame, (int(width * scale), int(height * scale)), interpolation=cv2.INTER_AREA)


def _is_dark_frame(frame) -> bool:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return float(gray.mean()) <= settings.dark_frame_threshold


def _frame_brightness(frame) -> float:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return float(gray.mean())
