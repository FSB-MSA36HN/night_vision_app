from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import torch


def _load_env_file(env_path: Path) -> None:
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_BACKEND_ROOT = Path(__file__).resolve().parents[1]

_load_env_file(_PROJECT_ROOT / ".env")
_load_env_file(_BACKEND_ROOT / ".env")


@dataclass(slots=True)
class Settings:
    app_name: str = "Night Vision Demo"
    app_root: Path = field(default_factory=lambda: Path(__file__).resolve().parents[2])
    upload_dir: Path = field(init=False)
    artifact_dir: Path = field(init=False)
    asset_dir: Path = field(init=False)
    yolo_weights: str = field(default_factory=lambda: os.getenv("YOLO_WEIGHTS", "backend/yolov8n.pt"))
    yolo_device: str = field(default_factory=lambda: os.getenv("YOLO_DEVICE", "cuda:0"))
    yolo_conf: float = field(default_factory=lambda: float(os.getenv("YOLO_CONF", "0.25")))
    yolo_imgsz: int = field(default_factory=lambda: int(os.getenv("YOLO_IMGSZ", "640")))
    enhancement_method: str = field(default_factory=lambda: os.getenv("ENHANCEMENT_METHOD", "clahe-fusion"))
    clahe_clip_limit: float = field(default_factory=lambda: float(os.getenv("CLAHE_CLIP_LIMIT", "2.0")))
    clahe_tile_grid_size: int = field(default_factory=lambda: max(1, int(os.getenv("CLAHE_TILE_GRID_SIZE", "8"))))
    clahe_gamma: float = field(default_factory=lambda: float(os.getenv("CLAHE_GAMMA", "5.0")))
    clahe_tophat_kernel: int = field(default_factory=lambda: max(1, int(os.getenv("CLAHE_TOPHAT_KERNEL", "7"))))
    include_bicycle: bool = field(default_factory=lambda: os.getenv("INCLUDE_BICYCLE", "false").lower() == "true")
    max_upload_mb: int = field(default_factory=lambda: int(os.getenv("MAX_UPLOAD_MB", "512")))
    max_image_width: int = field(default_factory=lambda: int(os.getenv("MAX_IMAGE_WIDTH", "1280")))
    max_image_height: int = field(default_factory=lambda: int(os.getenv("MAX_IMAGE_HEIGHT", "720")))
    enhance_every_n_frames: int = field(default_factory=lambda: max(1, int(os.getenv("ENHANCE_EVERY_N_FRAMES", "2"))))
    dark_frame_threshold: float = field(default_factory=lambda: float(os.getenv("DARK_FRAME_THRESHOLD", "75")))
    stream_max_width: int = field(default_factory=lambda: int(os.getenv("STREAM_MAX_WIDTH", "640")))
    stream_max_height: int = field(default_factory=lambda: int(os.getenv("STREAM_MAX_HEIGHT", "360")))
    stream_jpeg_quality: int = field(default_factory=lambda: min(95, max(40, int(os.getenv("STREAM_JPEG_QUALITY", "72")))))
    stream_target_fps: int = field(default_factory=lambda: min(30, max(1, int(os.getenv("STREAM_TARGET_FPS", "15")))))
    stream_enhance_every_n_frames: int = field(
        default_factory=lambda: max(1, int(os.getenv("STREAM_ENHANCE_EVERY_N_FRAMES", "1")))
    )
    stream_dark_hysteresis: float = field(
        default_factory=lambda: float(os.getenv("STREAM_DARK_HYSTERESIS", "10"))
    )
    stream_dark_hold_frames: int = field(
        default_factory=lambda: max(1, int(os.getenv("STREAM_DARK_HOLD_FRAMES", "12")))
    )

    def __post_init__(self) -> None:
        self.upload_dir = self.app_root / "storage" / "uploads"
        self.artifact_dir = self.app_root / "storage" / "artifacts"
        self.asset_dir = self.app_root / "assets"
        self.yolo_weights = str(self._resolve_optional_path(self.yolo_weights))
        self.yolo_device = self._resolve_runtime_device(self.yolo_device)

    def _resolve_path(self, raw_path: str) -> Path:
        path = Path(raw_path).expanduser()
        if not path.is_absolute():
            path = self.app_root / path
        return path.resolve()

    def _resolve_optional_path(self, raw_value: str) -> str:
        candidate = Path(raw_value).expanduser()
        if candidate.is_absolute() or candidate.parts:
            resolved = candidate if candidate.is_absolute() else self.app_root / candidate
            if resolved.exists():
                return str(resolved.resolve())
        return raw_value

    def _resolve_runtime_device(self, requested: str) -> str:
        normalized = requested.strip().lower()
        if normalized.startswith("cuda"):
            return requested if torch.cuda.is_available() else "cpu"
        if normalized == "mps":
            has_mps = getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()
            return "mps" if has_mps else "cpu"
        return requested


settings = Settings()
