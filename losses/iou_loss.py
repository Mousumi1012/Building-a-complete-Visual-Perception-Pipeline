"""Custom IoU loss 
"""

import torch
import torch.nn as nn

class IoULoss(nn.Module):

    def __init__(self, eps: float = 1e-6, reduction: str = "mean"):
        
        super().__init__()
        self.eps = eps
        if reduction not in {"none", "mean", "sum"}:
            raise ValueError(f"reduction must be 'none', 'mean', or 'sum', got {reduction}")
        self.reduction = reduction

    def forward(self, pred_boxes: torch.Tensor, target_boxes: torch.Tensor) -> torch.Tensor:
      
        # Validate input shapes
        assert pred_boxes.shape == target_boxes.shape, \
            f"Shape mismatch: pred {pred_boxes.shape} vs target {target_boxes.shape}"
        assert pred_boxes.shape[-1] == 4, \
            f"Expected last dimension to be 4, got {pred_boxes.shape[-1]}"
       
        pred_x1 = pred_boxes[..., 0] - pred_boxes[..., 2] / 2.0
        pred_y1 = pred_boxes[..., 1] - pred_boxes[..., 3] / 2.0
        pred_x2 = pred_boxes[..., 0] + pred_boxes[..., 2] / 2.0
        pred_y2 = pred_boxes[..., 1] + pred_boxes[..., 3] / 2.0
        
        target_x1 = target_boxes[..., 0] - target_boxes[..., 2] / 2.0
        target_y1 = target_boxes[..., 1] - target_boxes[..., 3] / 2.0
        target_x2 = target_boxes[..., 0] + target_boxes[..., 2] / 2.0
        target_y2 = target_boxes[..., 1] + target_boxes[..., 3] / 2.0
        
        inter_x1 = torch.max(pred_x1, target_x1)
        inter_y1 = torch.max(pred_y1, target_y1)
        inter_x2 = torch.min(pred_x2, target_x2)
        inter_y2 = torch.min(pred_y2, target_y2)
     
        inter_w = torch.clamp(inter_x2 - inter_x1, min=0.0)
        inter_h = torch.clamp(inter_y2 - inter_y1, min=0.0)
        inter_area = inter_w * inter_h
        
        # Compute union area
        pred_area = pred_boxes[..., 2] * pred_boxes[..., 3]
        target_area = target_boxes[..., 2] * target_boxes[..., 3]
        union_area = pred_area + target_area - inter_area
        
        # Compute IoU
        iou = inter_area / (union_area + self.eps)
        
        # Compute loss as 1 - IoU
        loss = 1.0 - iou
        
        # Apply reduction
        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        else:  # "none"
            return loss
