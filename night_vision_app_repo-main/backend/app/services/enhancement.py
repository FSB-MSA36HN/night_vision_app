from __future__ import annotations

import threading

import cv2
import numpy as np

from app.config import settings


class EnhancementService:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._clahe = cv2.createCLAHE(
            clipLimit=settings.clahe_clip_limit,
            tileGridSize=(settings.clahe_tile_grid_size, settings.clahe_tile_grid_size),
        )
        kernel_size = settings.clahe_tophat_kernel
        if kernel_size % 2 == 0:
            kernel_size += 1
        self._tophat_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))

    def is_configured(self) -> bool:
        return True

    def _enhance_array(self, frame: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        intensity = 255 - hsv[:, :, 2]

        clahe_intensity = self._clahe.apply(intensity)
        clahe_norm = clahe_intensity.astype(np.float32) / 255.0

        gamma_image = np.power(clahe_norm, settings.clahe_gamma)
        gamma_uint8 = np.clip(gamma_image * 255.0, 0, 255).astype(np.uint8)
        tophat_image = cv2.morphologyEx(gamma_uint8, cv2.MORPH_TOPHAT, self._tophat_kernel).astype(np.float32) / 255.0

        x = np.stack((clahe_norm.reshape(-1), tophat_image.reshape(-1)), axis=0)
        covariance = np.cov(x)
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        max_vector = eigenvectors[:, np.argmax(eigenvalues)]
        weights = max_vector / np.sum(max_vector)
        fused = np.clip(weights[0] * clahe_norm + weights[1] * tophat_image, 0.0, 1.0)

        hsv[:, :, 2] = ((1.0 - fused) * 255.0).astype(np.uint8)
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    def enhance_frame(self, frame: np.ndarray) -> np.ndarray:
        with self._lock:
            return self._enhance_array(frame)
