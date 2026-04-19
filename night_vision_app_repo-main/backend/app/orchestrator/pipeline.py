from __future__ import annotations

from collections import Counter
from pathlib import Path

import cv2

from app.config import settings
from app.core.jobs import JobContext, JobProcessor
from app.core.storage import storage_manager
from app.models.schemas import JobAssetMap, JobMetadata, JobSummary
from app.services.detection import DetectionService
from app.services.enhancement import EnhancementService


class PipelineProcessor(JobProcessor):
    def __init__(self, enhancement_service: EnhancementService, detection_service: DetectionService) -> None:
        self.enhancement_service = enhancement_service
        self.detection_service = detection_service

    def process(self, context: JobContext):
        return self._process_image(context)

    def _artifact_paths(self, job_id: str, filename: str) -> tuple[Path, Path]:
        _, artifact_dir = storage_manager.ensure_job_dirs(job_id)
        suffix = Path(filename).suffix.lower() or ".bin"
        enhanced_path = artifact_dir / "enhanced" / f"enhanced{suffix}"
        annotated_path = artifact_dir / "annotated" / f"annotated{suffix}"
        return enhanced_path, annotated_path

    def _resize_with_cap(self, frame, max_width: int, max_height: int):
        height, width = frame.shape[:2]
        scale = min(max_width / width, max_height / height, 1.0)
        if scale >= 1.0:
            return frame, width, height
        resized = cv2.resize(frame, (int(width * scale), int(height * scale)), interpolation=cv2.INTER_AREA)
        return resized, resized.shape[1], resized.shape[0]

    def _is_dark_frame(self, frame) -> bool:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return float(gray.mean()) <= settings.dark_frame_threshold

    def _process_image(self, context: JobContext):
        job = context.job
        context.report_progress(0.1, "loading-image")
        enhanced_path, annotated_path = self._artifact_paths(job.id, job.filename)
        warnings: list[str] = []

        original = cv2.imread(str(job.upload_path))
        if original is None:
            raise ValueError(f"Could not decode image: {job.upload_path.name}")
        original, _, _ = self._resize_with_cap(original, settings.max_image_width, settings.max_image_height)

        context.report_progress(0.35, "enhancing")
        try:
            if self._is_dark_frame(original):
                enhanced = self.enhancement_service.enhance_frame(original)
            else:
                warnings.append("Enhancement skipped because the image brightness exceeded the configured dark threshold.")
                enhanced = original.copy()
        except Exception as exc:
            warnings.append(f"Enhancement failed, detection used the resized original image: {exc}")
            enhanced = original.copy()

        context.report_progress(0.7, "detecting")
        annotated, detections = self.detection_service.detect_image(enhanced)
        cv2.imwrite(str(enhanced_path), enhanced)
        cv2.imwrite(str(annotated_path), annotated)

        metadata = JobMetadata(
            media_type="image",
            filename=job.filename,
            content_type=job.content_type,
            warnings=warnings,
            summary=JobSummary(
                total_frames=1,
                processed_frames=1,
                detections_by_class=dict(Counter(item.class_name for item in detections)),
            ),
            image_detections=detections,
        )
        payload = metadata.model_dump(mode="json")
        storage_manager.write_metadata(job.id, payload)
        job.assets = JobAssetMap(
            original=f"/api/jobs/{job.id}/assets/original",
            enhanced=f"/api/jobs/{job.id}/assets/enhanced",
            annotated=f"/api/jobs/{job.id}/assets/annotated",
        )
        job.metadata = metadata
        return job
