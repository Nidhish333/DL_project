from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

from .detector import FrameOutput
from .duo_losses import semantic_entropy


RAW_BOX_COLOR: Tuple[int, int, int] = (40, 40, 255)       # bright red in BGR
DUO_BOX_COLOR: Tuple[int, int, int] = (255, 255, 0)       # bright cyan in BGR
TEXT_COLOR: Tuple[int, int, int] = (255, 255, 255)
LABEL_BG_COLOR: Tuple[int, int, int] = (18, 18, 18)
OUTLINE_COLOR: Tuple[int, int, int] = (255, 255, 255)
TITLE_BAR_COLOR: Tuple[int, int, int] = (20, 20, 20)


def _panel_style_from_title(title: str) -> Tuple[Tuple[int, int, int], str]:
    title_lower = title.lower()
    if "duo" in title_lower:
        return DUO_BOX_COLOR, "DUO"
    return RAW_BOX_COLOR, "RAW"



def _safe_box(box: np.ndarray, width: int, height: int) -> Tuple[int, int, int, int]:
    x1, y1, x2, y2 = [int(v) for v in box.tolist()]
    x1 = max(0, min(x1, width - 1))
    y1 = max(0, min(y1, height - 1))
    x2 = max(0, min(x2, width - 1))
    y2 = max(0, min(y2, height - 1))
    if x2 <= x1:
        x2 = min(width - 1, x1 + 1)
    if y2 <= y1:
        y2 = min(height - 1, y1 + 1)
    return x1, y1, x2, y2



def draw_predictions(
    frame_bgr: np.ndarray,
    output: FrameOutput,
    title: str,
    score_thresh: float = 0.45,
    top_k: int = 5,
) -> np.ndarray:
    canvas = frame_bgr.copy()
    box_color, panel_tag = _panel_style_from_title(title)
    height, width = canvas.shape[:2]

    if output.logits.numel() > 0:
        ent = semantic_entropy(output.logits).detach().cpu().numpy()
    else:
        ent = np.empty((0,), dtype=np.float32)

    valid_indices = []
    for idx in range(output.scores.shape[0]):
        score = float(output.scores[idx].detach().cpu())
        if score >= score_thresh:
            valid_indices.append((idx, score))

    valid_indices.sort(key=lambda x: x[1], reverse=True)
    if top_k is not None and top_k > 0:
        valid_indices = valid_indices[:top_k]

    for idx, score in valid_indices:
        box = output.boxes_xyxy_abs[idx].detach().cpu().numpy()
        label_id = int(output.labels[idx].detach().cpu())
        label = output.id2label.get(label_id, str(label_id))
        entropy = float(ent[idx]) if idx < len(ent) else 0.0

        x1, y1, x2, y2 = _safe_box(box, width, height)

        # Thick white outline first so our boxes visually override the existing green ones.
        cv2.rectangle(canvas, (x1, y1), (x2, y2), OUTLINE_COLOR, 5)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), box_color, 3)

        text = f"{panel_tag} {label} {score:.2f} U={entropy:.02f}"
        (text_w, text_h), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2)

        label_x1 = x1
        label_y2 = max(text_h + baseline + 8, y1)
        label_y1 = max(0, label_y2 - (text_h + baseline + 10))
        label_x2 = min(width - 1, label_x1 + text_w + 12)

        cv2.rectangle(canvas, (label_x1, label_y1), (label_x2, label_y2), LABEL_BG_COLOR, -1)
        cv2.rectangle(canvas, (label_x1, label_y1), (label_x2, label_y2), box_color, 2)
        cv2.putText(
            canvas,
            text,
            (label_x1 + 6, label_y2 - baseline - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            TEXT_COLOR,
            2,
            cv2.LINE_AA,
        )

    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 30), TITLE_BAR_COLOR, -1)
    cv2.putText(canvas, title, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.66, TEXT_COLOR, 2, cv2.LINE_AA)
    return canvas



def make_side_by_side(left_bgr: np.ndarray, right_bgr: np.ndarray, gap: int = 8) -> np.ndarray:
    h = max(left_bgr.shape[0], right_bgr.shape[0])
    if left_bgr.shape[0] != h:
        left_bgr = cv2.resize(left_bgr, (left_bgr.shape[1], h))
    if right_bgr.shape[0] != h:
        right_bgr = cv2.resize(right_bgr, (right_bgr.shape[1], h))

    spacer = np.full((h, gap, 3), 20, dtype=np.uint8)
    return np.concatenate([left_bgr, spacer, right_bgr], axis=1)



def save_sample_frames(frames: List[np.ndarray], output_dir: str | Path, prefix: str) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for idx, frame in enumerate(frames):
        cv2.imwrite(str(output_dir / f"{prefix}_{idx:03d}.jpg"), frame)
