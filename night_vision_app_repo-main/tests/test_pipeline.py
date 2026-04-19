from __future__ import annotations

import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

try:
    import cv2
    import numpy as np
    import pydantic  # noqa: F401
except ModuleNotFoundError as exc:  # pragma: no cover - test environment dependent
    raise unittest.SkipTest(f"Optional test dependency missing: {exc}") from exc

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.config import settings
from app.core.jobs import JobContext, JobManager, JobRecord
from app.models.schemas import BoundingBox, DetectionItem
from app.orchestrator.pipeline import PipelineProcessor


class FakeEnhancementService:
    def enhance_frame(self, frame: np.ndarray) -> np.ndarray:
        return np.clip(frame.astype(np.int16) + 10, 0, 255).astype(np.uint8)


class FakeDetectionService:
    def detect_image(self, frame: np.ndarray):
        annotated = frame.copy()
        cv2.rectangle(annotated, (4, 4), (20, 20), (0, 255, 0), 1)
        return annotated, [
            DetectionItem(
                class_name="person",
                conf=0.91,
                bbox=BoundingBox(x1=4, y1=4, x2=20, y2=20),
            )
        ]


class FakeProcessor:
    def process(self, context: JobContext) -> JobRecord:
        time.sleep(0.05)
        context.report_progress(0.5, "halfway")
        context.job.step = "fake-done"
        return context.job


class PipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        base = Path(self.temp_dir.name)
        settings.upload_dir = base / "uploads"
        settings.artifact_dir = base / "artifacts"
        settings.upload_dir.mkdir(parents=True, exist_ok=True)
        settings.artifact_dir.mkdir(parents=True, exist_ok=True)
        self.processor = PipelineProcessor(FakeEnhancementService(), FakeDetectionService())

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def _make_job(self, media_type: str, filename: str, upload_path: Path) -> JobRecord:
        return JobRecord(
            id="job-1",
            media_type=media_type,  # type: ignore[arg-type]
            filename=filename,
            content_type="image/png",
            upload_path=upload_path,
        )

    def test_image_pipeline_creates_metadata_and_assets(self) -> None:
        image_path = settings.upload_dir / "image.png"
        image_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(image_path), np.full((32, 32, 3), 20, dtype=np.uint8))

        job = self._make_job("image", "image.png", image_path)
        result = self.processor.process(JobContext(job=job, report_progress=lambda *_: None))

        self.assertEqual(result.metadata.summary.processed_frames, 1)
        self.assertIn("person", result.metadata.summary.detections_by_class)
        metadata_path = settings.artifact_dir / job.id / "metadata.json"
        self.assertTrue(metadata_path.exists())
        payload = json.loads(metadata_path.read_text(encoding="utf-8"))
        self.assertEqual(payload["media_type"], "image")

    def test_job_manager_processes_queue(self) -> None:
        upload_path = settings.upload_dir / "placeholder.png"
        upload_path.parent.mkdir(parents=True, exist_ok=True)
        upload_path.write_bytes(b"ok")

        manager = JobManager(processor=FakeProcessor())
        job = manager.create_job("image", "placeholder.png", "image/png", upload_path, job_id="job-queue")

        deadline = time.time() + 2
        while time.time() < deadline:
            current = manager.get(job.id)
            if current and current.status == "done":
                break
            time.sleep(0.02)

        current = manager.get(job.id)
        assert current is not None
        self.assertEqual(current.status, "done")
        self.assertEqual(current.step, "completed")

    def test_backend_requirements_do_not_include_batch_video_tracking_dependency(self) -> None:
        requirements_path = Path(__file__).resolve().parents[1] / "backend" / "requirements.txt"
        requirements = requirements_path.read_text(encoding="utf-8")

        self.assertIn("ultralytics", requirements)
        self.assertNotIn("lap>=0.5.12", requirements)


if __name__ == "__main__":
    unittest.main()
