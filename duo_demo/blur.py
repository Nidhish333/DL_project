from __future__ import annotations

import cv2
import numpy as np



def _motion_kernel(kernel_size: int, angle_deg: float) -> np.ndarray:
    kernel_size = max(3, int(kernel_size) | 1)
    kernel = np.zeros((kernel_size, kernel_size), dtype=np.float32)
    kernel[kernel_size // 2, :] = 1.0

    center = (kernel_size / 2 - 0.5, kernel_size / 2 - 0.5)
    rot = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    rotated = cv2.warpAffine(kernel, rot, (kernel_size, kernel_size))
    denom = rotated.sum()
    if denom <= 0:
        rotated[kernel_size // 2, :] = 1.0
        denom = rotated.sum()
    return rotated / denom



def apply_motion_blur(frame_bgr: np.ndarray, kernel_size: int = 31, angle_deg: float = 0.0) -> np.ndarray:
    kernel = _motion_kernel(kernel_size, angle_deg)
    return cv2.filter2D(frame_bgr, -1, kernel)
