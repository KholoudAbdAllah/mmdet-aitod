# Copyright (c) OpenMMLab. All rights reserved.
import torch
import torch.nn as nn

from mmdet.core import bbox_overlaps
from ..builder import LOSSES
from .utils import weighted_loss


@weighted_loss
def hybrid_nwd_mpdiou_loss(pred, target, alpha=0.5, beta=0.5, eps=1e-6):
    nwd = bbox_overlaps(pred, target, is_aligned=True, mode='nwd').clamp(min=eps)
    nwd_loss = 1 - nwd

    # MPDIoU
    x1p, y1p, x2p, y2p = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
    x1t, y1t, x2t, y2t = target[:, 0], target[:, 1], target[:, 2], target[:, 3]
    inter_x1 = torch.max(x1p, x1t)
    inter_y1 = torch.max(y1p, y1t)
    inter_x2 = torch.min(x2p, x2t)
    inter_y2 = torch.min(y2p, y2t)
    inter = (inter_x2 - inter_x1).clamp(min=0) * (inter_y2 - inter_y1).clamp(min=0)
    area_p = (x2p - x1p).clamp(min=0) * (y2p - y1p).clamp(min=0)
    area_t = (x2t - x1t).clamp(min=0) * (y2t - y1t).clamp(min=0)
    union = area_p + area_t - inter + eps
    iou = inter / union

    # minimum points distance penalty
    w = torch.max(x2p, x2t) - torch.min(x1p, x1t) + eps
    h = torch.max(y2p, y2t) - torch.min(y1p, y1t) + eps
    d1 = (x1p - x1t) ** 2 + (y1p - y1t) ** 2
    d2 = (x2p - x2t) ** 2 + (y2p - y2t) ** 2
    mpdiou = iou - (d1 + d2) / (w ** 2 + h ** 2 + eps)
    mpdiou_loss = 1 - mpdiou.clamp(min=-1.0, max=1.0)

    return alpha * nwd_loss + beta * mpdiou_loss


@LOSSES.register_module()
class HybridNWDMPDIoULoss(nn.Module):
    def __init__(self, alpha=0.5, beta=0.5, eps=1e-6, reduction='mean', loss_weight=1.0):
        super(HybridNWDMPDIoULoss, self).__init__()
        self.alpha = alpha
        self.beta = beta
        self.eps = eps
        self.reduction = reduction
        self.loss_weight = loss_weight

    def forward(self, pred, target, weight=None, avg_factor=None, reduction_override=None, **kwargs):
        assert reduction_override in (None, 'none', 'mean', 'sum')
        reduction = reduction_override if reduction_override else self.reduction
        if (weight is not None) and (not torch.any(weight > 0)) and (reduction != 'none'):
            if pred.dim() == weight.dim() + 1:
                weight = weight.unsqueeze(1)
            return (pred * weight).sum()
        if weight is not None and weight.dim() > 1:
            assert weight.shape == pred.shape
            weight = weight.mean(-1)
        loss = self.loss_weight * hybrid_nwd_mpdiou_loss(
            pred, target, weight, alpha=self.alpha, beta=self.beta, eps=self.eps,
            reduction=reduction, avg_factor=avg_factor, **kwargs)
        return loss
