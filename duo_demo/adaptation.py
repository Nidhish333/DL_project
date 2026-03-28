from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import torch

from .detector import DuoDetrWrapper, FrameOutput
from .duo_losses import CFLoss, make_soft_box_mask, masked_geometry_surrogate, semantic_entropy


class DuoAdaptor:
    def __init__(
        self,
        wrapper: DuoDetrWrapper,
        lr: float = 2e-5,
        lambda_geom: float = 0.5,
        cfl_alpha: float = 4.0,
        cfl_gamma: float = 2.0,
        cfl_temp: float = 1.0,
        topk: int = 12,
    ) -> None:
        self.wrapper = wrapper
        self.topk = int(topk)
        params = self.wrapper.adaptation_parameters()
        self.optimizer = torch.optim.Adam(params, lr=lr)
        self.cf_loss = CFLoss(alpha=cfl_alpha, gamma=cfl_gamma, temp=cfl_temp, reduction="mean")
        self.lambda_geom = float(lambda_geom)

    def _empty_stats(self) -> Dict[str, float]:
        return {
            "num_kept": 0.0,
            "semantic_entropy": 0.0,
            "cfl_loss": 0.0,
            "geom_loss": 0.0,
            "total_loss": 0.0,
            "adaptation_skipped": 1.0,
        }

    def _compute_loss(self, image_rgb: np.ndarray) -> Tuple[Optional[torch.Tensor], Dict[str, float], FrameOutput]:
        device = self.wrapper.device
        frame = self.wrapper.forward(image_rgb)

        # Important: some blurred frames may produce no detections after thresholding.
        # In that case there is no meaningful DUO loss to optimize, so we must skip the
        # gradient step instead of returning a plain zero tensor and calling backward() on it.
        if frame.logits.numel() == 0:
            return None, self._empty_stats(), frame

        scores = frame.scores
        keep_n = min(self.topk, scores.numel())
        if keep_n <= 0:
            return None, self._empty_stats(), frame

        topk_idx = torch.topk(scores, k=keep_n).indices
        logits_top = frame.logits[topk_idx]
        boxes_top = frame.boxes_xyxy_norm[topk_idx]
        scores_top = frame.scores[topk_idx]

        cfl = self.cf_loss(logits_top)

        image_tensor = torch.from_numpy(image_rgb).to(device=device, dtype=torch.float32).permute(2, 0, 1) / 255.0
        h, w = image_rgb.shape[:2]
        soft_mask = make_soft_box_mask(boxes_top, scores_top, h, w)
        geom, _ = masked_geometry_surrogate(soft_mask, image_tensor)

        total = cfl + self.lambda_geom * geom
        entropy_mean = semantic_entropy(logits_top).mean()
        stats = {
            "num_kept": float(keep_n),
            "semantic_entropy": float(entropy_mean.detach().cpu()),
            "cfl_loss": float(cfl.detach().cpu()),
            "geom_loss": float(geom.detach().cpu()),
            "total_loss": float(total.detach().cpu()),
            "adaptation_skipped": 0.0,
        }
        return total, stats, frame

    def adapt_on_frame(self, image_rgb: np.ndarray, steps: int = 1) -> Tuple[FrameOutput, Dict[str, float]]:
        self.wrapper.model.train()
        latest_stats: Dict[str, float] = self._empty_stats()

        for _ in range(max(1, int(steps))):
            self.optimizer.zero_grad(set_to_none=True)
            total_loss, stats, _ = self._compute_loss(image_rgb)
            latest_stats = stats

            # Skip adaptation on frames where no detections survive thresholding,
            # or where the computed loss is not connected to an autograd graph.
            if total_loss is None or (not total_loss.requires_grad):
                continue

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.optimizer.param_groups[0]["params"], max_norm=1.0)
            self.optimizer.step()

        self.wrapper.model.eval()
        with torch.no_grad():
            final_frame = self.wrapper.forward(image_rgb)
        return final_frame, latest_stats

    @torch.no_grad()
    def raw_on_frame(self, image_rgb: np.ndarray) -> Tuple[FrameOutput, Dict[str, float]]:
        self.wrapper.model.eval()
        frame = self.wrapper.forward(image_rgb)
        if frame.logits.numel() == 0:
            return frame, self._empty_stats()
        entropy = semantic_entropy(frame.logits).mean().item()
        return frame, {
            "num_kept": float(frame.logits.shape[0]),
            "semantic_entropy": float(entropy),
            "cfl_loss": 0.0,
            "geom_loss": 0.0,
            "total_loss": 0.0,
            "adaptation_skipped": 0.0,
        }
