from __future__ import annotations

import queue
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from app.models.schemas import JobAssetMap, JobMetadata, JobResponse, MediaType


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


@dataclass
class JobRecord:
    id: str
    media_type: MediaType
    filename: str
    content_type: str
    upload_path: Path
    created_at: datetime = field(default_factory=utcnow)
    updated_at: datetime = field(default_factory=utcnow)
    status: str = "queued"
    progress: float = 0.0
    step: str = "queued"
    error: str | None = None
    assets: JobAssetMap = field(default_factory=JobAssetMap)
    metadata: JobMetadata | None = None

    def to_response(self) -> JobResponse:
        return JobResponse(
            id=self.id,
            status=self.status,
            media_type=self.media_type,
            filename=self.filename,
            progress=self.progress,
            step=self.step,
            error=self.error,
            created_at=self.created_at,
            updated_at=self.updated_at,
            assets=self.assets,
            metadata=self.metadata,
        )


@dataclass
class JobContext:
    job: JobRecord
    report_progress: Callable[[float, str], None]


class JobProcessor:
    def process(self, context: JobContext) -> JobRecord:
        raise NotImplementedError


class JobManager:
    def __init__(self, processor: JobProcessor) -> None:
        self._processor = processor
        self._jobs: dict[str, JobRecord] = {}
        self._queue: queue.Queue[str] = queue.Queue()
        self._lock = threading.Lock()
        self._worker = threading.Thread(target=self._worker_loop, daemon=True, name="night-vision-worker")
        self._worker.start()

    def next_job_id(self) -> str:
        return uuid.uuid4().hex

    def create_job(
        self,
        media_type: MediaType,
        filename: str,
        content_type: str,
        upload_path: Path,
        *,
        job_id: str | None = None,
    ) -> JobRecord:
        job_id = job_id or self.next_job_id()
        job = JobRecord(
            id=job_id,
            media_type=media_type,
            filename=filename,
            content_type=content_type,
            upload_path=upload_path,
        )
        with self._lock:
            self._jobs[job_id] = job
        self._queue.put(job_id)
        return job

    def get(self, job_id: str) -> JobRecord | None:
        with self._lock:
            return self._jobs.get(job_id)

    def list(self) -> list[JobRecord]:
        with self._lock:
            return sorted(self._jobs.values(), key=lambda item: item.created_at, reverse=True)

    def _update(self, job_id: str, **changes: object) -> None:
        with self._lock:
            job = self._jobs[job_id]
            for key, value in changes.items():
                setattr(job, key, value)
            job.updated_at = utcnow()

    def _worker_loop(self) -> None:
        while True:
            job_id = self._queue.get()
            job = self.get(job_id)
            if job is None:
                continue
            self._update(job_id, status="running", progress=0.01, step="starting", error=None)
            try:
                context = JobContext(job=job, report_progress=lambda progress, step: self._update(job_id, progress=progress, step=step))
                result = self._processor.process(context)
                self._update(
                    job_id,
                    status="done",
                    progress=1.0,
                    step="completed",
                    assets=result.assets,
                    metadata=result.metadata,
                    error=None,
                )
            except Exception as exc:  # pragma: no cover - the API should surface failures, not hide them
                self._update(job_id, status="failed", progress=1.0, step="failed", error=str(exc))
            finally:
                self._queue.task_done()
