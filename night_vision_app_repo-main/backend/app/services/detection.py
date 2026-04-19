from __future__ import annotations

import threading

import numpy as np

from app.config import settings
from app.models.schemas import BoundingBox, DetectionItem


class DetectionService:
    def __init__(self) -> None:
        self._model = None
        self._lock = threading.RLock()

    @property
    def allowed_classes(self) -> list[str]:
        classes = ["person", "car", "motorcycle", "bus", "truck"]
        if settings.include_bicycle:
            classes.append("bicycle")
        return classes

    def _load_model(self):
        if self._model is not None:
            return self._model
        from ultralytics import YOLO

        self._model = YOLO(settings.yolo_weights)
        return self._model

    def _class_ids(self, names: dict[int, str]) -> list[int]:
        allowed = set(self.allowed_classes)
        return [idx for idx, name in names.items() if name in allowed]

    def _extract_detections(self, result) -> list[DetectionItem]:
        if result.boxes is None or len(result.boxes) == 0:
            return []
        names = result.names
        boxes = result.boxes.cpu()
        output: list[DetectionItem] = []
        ids = boxes.id.int().tolist() if boxes.id is not None else [None] * len(boxes)
        for index in range(len(boxes)):
            xyxy = boxes.xyxy[index].tolist()
            class_id = int(boxes.cls[index].item())
            output.append(
                DetectionItem(
                    class_name=names[class_id],
                    conf=float(boxes.conf[index].item()),
                    bbox=BoundingBox(x1=xyxy[0], y1=xyxy[1], x2=xyxy[2], y2=xyxy[3]),
                    track_id=ids[index],
                )
            )
        return output

    def detect_image(self, frame: np.ndarray) -> tuple[np.ndarray, list[DetectionItem]]:
        with self._lock:
            model = self._load_model()
            class_ids = self._class_ids(model.names)
            results = model.predict(
                source=frame,
                verbose=False,
                conf=settings.yolo_conf,
                classes=class_ids,
                imgsz=settings.yolo_imgsz,
                device=settings.yolo_device,
            )
            result = results[0]
            return result.plot(), self._extract_detections(result)

