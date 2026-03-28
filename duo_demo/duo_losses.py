from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class CFLoss(nn.Module):
    """Conjugate Focal Loss block published in the DUO repo README."""

    def __init__(self, alpha: float = 4.0, gamma: float = 2.0, temp: float = 1.0, reduction: str = "mean"):
        super().__init__()
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.temp = float(temp)
        self.reduction = reduction

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        if logits.ndim != 2:
            raise ValueError(f"Expected 2D logits, got shape {tuple(logits.shape)}")

        p = F.softmax(logits / self.temp, dim=-1)
        log_p = torch.log(p + 1e-12)
        outer_pp = torch.einsum("bi,bj->bij", p, p)
        eye = torch.eye(p.size(1), device=p.device, dtype=p.dtype).unsqueeze(0)

        term1 = self.gamma * (1.0 - log_p).unsqueeze(2) * outer_pp
        term2 = self.gamma * torch.diag_embed(p * log_p)
        mat = eye + term1 - term2

        # Small diagonal boost for stability in notebook environments.
        mat = mat + 1e-4 * eye
        pse_label = torch.linalg.solve(mat, p.unsqueeze(2)).squeeze(2)

        weight = (1.0 - p) ** self.gamma
        loss = -self.alpha * torch.sum(weight * log_p * pse_label, dim=-1)

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss



def semantic_entropy(logits: torch.Tensor) -> torch.Tensor:
    probs = torch.softmax(logits, dim=-1)
    return -(probs * torch.log(probs + 1e-12)).sum(dim=-1)



def make_soft_box_mask(
    boxes_xyxy_norm: torch.Tensor,
    scores: torch.Tensor,
    height: int,
    width: int,
    sharpness: float = 80.0,
) -> torch.Tensor:
    """Create a differentiable soft mask from normalized xyxy boxes."""
    if boxes_xyxy_norm.numel() == 0:
        return torch.zeros((height, width), device=boxes_xyxy_norm.device)

    ys = torch.linspace(0.0, 1.0, height, device=boxes_xyxy_norm.device)
    xs = torch.linspace(0.0, 1.0, width, device=boxes_xyxy_norm.device)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    xx = xx.unsqueeze(0)
    yy = yy.unsqueeze(0)

    x1 = boxes_xyxy_norm[:, 0].view(-1, 1, 1)
    y1 = boxes_xyxy_norm[:, 1].view(-1, 1, 1)
    x2 = boxes_xyxy_norm[:, 2].view(-1, 1, 1)
    y2 = boxes_xyxy_norm[:, 3].view(-1, 1, 1)

    inside_x = torch.sigmoid(sharpness * (xx - x1)) * torch.sigmoid(sharpness * (x2 - xx))
    inside_y = torch.sigmoid(sharpness * (yy - y1)) * torch.sigmoid(sharpness * (y2 - yy))
    soft_boxes = inside_x * inside_y

    weighted = soft_boxes * scores.view(-1, 1, 1)
    return weighted.max(dim=0).values.clamp(0.0, 1.0)



def image_gradient_magnitude(image_chw: torch.Tensor) -> torch.Tensor:
    if image_chw.ndim != 3:
        raise ValueError("image_chw must be [C,H,W]")
    gray = image_chw.mean(dim=0, keepdim=True)
    dx = gray[:, :, 1:] - gray[:, :, :-1]
    dy = gray[:, 1:, :] - gray[:, :-1, :]
    dx = F.pad(dx, (0, 1, 0, 0))
    dy = F.pad(dy, (0, 0, 0, 1))
    return torch.sqrt(dx.pow(2) + dy.pow(2) + 1e-12).squeeze(0)



def masked_geometry_surrogate(mask_hw: torch.Tensor, image_chw: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Edge-aware spatial regularizer used as a lightweight DUO geometry surrogate.

    Returns:
        loss, grad_mag
    """
    grad_mag = image_gradient_magnitude(image_chw)
    mask_dx = mask_hw[:, 1:] - mask_hw[:, :-1]
    mask_dy = mask_hw[1:, :] - mask_hw[:-1, :]
    mask_dx = F.pad(mask_dx, (0, 1, 0, 0))
    mask_dy = F.pad(mask_dy, (0, 0, 0, 1))

    smoothness = (mask_dx.abs() + mask_dy.abs()) * torch.exp(-grad_mag)
    loss = smoothness.mean()
    return loss, grad_mag
