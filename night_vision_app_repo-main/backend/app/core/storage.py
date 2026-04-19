from __future__ import annotations

import json
import shutil
from pathlib import Path

from app.config import settings


class StorageManager:
    def __init__(self) -> None:
        settings.upload_dir.mkdir(parents=True, exist_ok=True)
        settings.artifact_dir.mkdir(parents=True, exist_ok=True)

    def ensure_job_dirs(self, job_id: str) -> tuple[Path, Path]:
        upload_dir = settings.upload_dir / job_id / "original"
        artifact_dir = settings.artifact_dir / job_id
        upload_dir.mkdir(parents=True, exist_ok=True)
        (artifact_dir / "enhanced").mkdir(parents=True, exist_ok=True)
        (artifact_dir / "annotated").mkdir(parents=True, exist_ok=True)
        return upload_dir, artifact_dir

    def save_upload_bytes(self, job_id: str, filename: str, data: bytes) -> Path:
        upload_dir, _ = self.ensure_job_dirs(job_id)
        target = upload_dir / filename
        target.write_bytes(data)
        return target

    def write_metadata(self, job_id: str, payload: dict) -> Path:
        _, artifact_dir = self.ensure_job_dirs(job_id)
        target = artifact_dir / "metadata.json"
        target.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return target

    def copy_original_to_artifact(self, job_id: str, source: Path) -> Path:
        _, artifact_dir = self.ensure_job_dirs(job_id)
        target = artifact_dir / source.name
        shutil.copy2(source, target)
        return target


storage_manager = StorageManager()
