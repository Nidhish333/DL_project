from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Tuple

import cv2
import numpy as np



def read_video_frames(video_path: str, max_frames: int | None = None, frame_stride: int = 1) -> Tuple[List[np.ndarray], float]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if fps and fps > 0 else 20.0

    frames: List[np.ndarray] = []
    index = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if index % max(1, frame_stride) == 0:
            frames.append(frame)
            if max_frames is not None and len(frames) >= max_frames:
                break
        index += 1

    cap.release()
    return frames, float(fps / max(1, frame_stride))



def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path



def write_video(video_path: str | Path, frames_bgr: Iterable[np.ndarray], fps: float) -> None:
    frames_bgr = list(frames_bgr)
    if not frames_bgr:
        raise ValueError("No frames to write")

    h, w = frames_bgr[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, fps, (w, h))
    for frame in frames_bgr:
        if frame.shape[:2] != (h, w):
            frame = cv2.resize(frame, (w, h))
        writer.write(frame)
    writer.release()
