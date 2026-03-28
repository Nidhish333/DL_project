from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import torch
from PIL import Image
from transformers import DetrForObjectDetection, DetrImageProcessor


@dataclass
class FrameOutput:
    logits: torch.Tensor
    pred_boxes_cxcywh: torch.Tensor
    scores: torch.Tensor
    labels: torch.Tensor
    boxes_xyxy_abs: torch.Tensor
    boxes_xyxy_norm: torch.Tensor
    kept_indices: torch.Tensor
    id2label: Dict[int, str]


class DuoDetrWrapper:
    def __init__(self, model_name: str, device: str = "cuda") -> None:
        self.device = torch.device(device if torch.cuda.is_available() and device == "cuda" else "cpu")
        self.processor = DetrImageProcessor.from_pretrained(model_name)
        self.model = DetrForObjectDetection.from_pretrained(model_name).to(self.device)
        self.id2label = self.model.config.id2label

    def clone_for_adaptation(self) -> "DuoDetrWrapper":
        cloned = DuoDetrWrapper.__new__(DuoDetrWrapper)
        cloned.device = self.device
        cloned.processor = self.processor
        cloned.model = DetrForObjectDetection.from_pretrained(self.model.name_or_path).to(self.device)
        cloned.id2label = self.id2label
        return cloned

    def _prepare(self, image_rgb: np.ndarray) -> Dict[str, torch.Tensor]:
        pil = Image.fromarray(image_rgb)
        encoded = self.processor(images=pil, return_tensors="pt")
        return {k: v.to(self.device) for k, v in encoded.items()}

    @staticmethod
    def _cxcywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
        cx, cy, w, h = boxes.unbind(dim=-1)
        x1 = cx - 0.5 * w
        y1 = cy - 0.5 * h
        x2 = cx + 0.5 * w
        y2 = cy + 0.5 * h
        return torch.stack([x1, y1, x2, y2], dim=-1)

    def forward(self, image_rgb: np.ndarray, score_thresh: float = 0.45) -> FrameOutput:
        inputs = self._prepare(image_rgb)
        outputs = self.model(**inputs)

        logits = outputs.logits[0, :, :-1]
        probs = torch.softmax(outputs.logits[0], dim=-1)
        scores, labels = probs[:, :-1].max(dim=-1)

        kept = torch.where(scores >= score_thresh)[0]
        kept_logits = logits[kept]
        kept_boxes_cxcywh = outputs.pred_boxes[0, kept]
        kept_scores = scores[kept]
        kept_labels = labels[kept]

        h, w = image_rgb.shape[:2]
        boxes_xyxy_norm = self._cxcywh_to_xyxy(kept_boxes_cxcywh).clamp(0.0, 1.0)
        scale = torch.tensor([w, h, w, h], device=self.device, dtype=boxes_xyxy_norm.dtype)
        boxes_xyxy_abs = boxes_xyxy_norm * scale

        return FrameOutput(
            logits=kept_logits,
            pred_boxes_cxcywh=kept_boxes_cxcywh,
            scores=kept_scores,
            labels=kept_labels,
            boxes_xyxy_abs=boxes_xyxy_abs,
            boxes_xyxy_norm=boxes_xyxy_norm,
            kept_indices=kept,
            id2label=self.id2label,
        )

    def adaptation_parameters(self) -> List[torch.nn.Parameter]:
        """Select a small, robust adaptation set.

        The earlier version matched a few very specific parameter-name strings.
        On some Transformers/Kaggle combinations those names do not all exist,
        which can leave *zero* trainable parameters. In that case the forward pass
        builds tensors with requires_grad=False and backward() fails with:
        "element 0 of tensors does not require grad and does not have a grad_fn".

        To avoid that, we:
        1) freeze everything first,
        2) select broad, stable name patterns for DETR heads and decoder,
        3) fall back to the last few parameters if the expected names are absent.
        """
        named = list(self.model.named_parameters())

        for _, param in named:
            param.requires_grad_(False)

        selected: List[torch.nn.Parameter] = []
        preferred_patterns = [
            "class_labels_classifier",
            "bbox_predictor",
            "model.decoder.layers",      # robust across decoder layer indices
            "model.decoder.layernorm",
            "model.decoder.layer_norm",  # alternate naming in some versions
        ]

        for name, param in named:
            if any(pattern in name for pattern in preferred_patterns):
                param.requires_grad_(True)
                selected.append(param)

        if not selected:
            # Fallback: keep a very small tail of parameters trainable so the
            # demo always has a valid autograd path even if naming differs.
            for _, param in named[-20:]:
                param.requires_grad_(True)
                selected.append(param)

        return selected
