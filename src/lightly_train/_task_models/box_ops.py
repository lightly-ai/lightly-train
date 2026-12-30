#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.#
"""
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
https://github.com/facebookresearch/detr/blob/main/util/box_ops.py
"""

from __future__ import annotations

import logging

import torch
from torch import Tensor
from torchvision.ops.boxes import box_area

_logger = logging.getLogger(__name__)
_invalid_bbox_warning_emitted = False


def box_cxcywh_to_xyxy(x: Tensor) -> Tensor:
    x_c, y_c, w, h = x.unbind(-1)
    b = [(x_c - 0.5 * w), (y_c - 0.5 * h), (x_c + 0.5 * w), (y_c + 0.5 * h)]
    return torch.stack(b, dim=-1)


def box_xyxy_to_cxcywh(x: Tensor) -> Tensor:
    x0, y0, x1, y1 = x.unbind(-1)
    b = [(x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0), (y1 - y0)]
    return torch.stack(b, dim=-1)


def sanitize_boxes_cxcywh_normalized(boxes: Tensor) -> Tensor:
    """Sanitize normalized ``cxcywh`` boxes predicted by the decoder.

    The RT-DETR matcher and criterion operate on boxes normalized by image
    size. We therefore map NaN to ``0``, ``-inf`` to ``0``, ``+inf`` to ``1``,
    and clamp all coordinates to ``[0, 1]`` before downstream L1/IoU/GIoU
    computations.
    """
    global _invalid_bbox_warning_emitted

    if not _invalid_bbox_warning_emitted:
        invalid_mask = ~torch.isfinite(boxes)
        if invalid_mask.any():
            _logger.warning(
                "Found invalid predicted bbox values (NaN/inf) before "
                "sanitization. This usually indicates numerical instability "
                "upstream."
            )
            _invalid_bbox_warning_emitted = True

    boxes = torch.nan_to_num(boxes, nan=0.0, posinf=1.0, neginf=0.0)
    return boxes.clamp(min=0.0, max=1.0)


def box_iou(boxes1: Tensor, boxes2: Tensor, eps: float | None = None) -> Tensor:
    """Compute the IoU between all pairs of boxes.

    Args:
        boxes1: Boxes of shape (..., N, 4) in xyxy format.
        boxes2: Boxes of shape (..., M, 4) in xyxy format.
        eps: Lower bound for the denominator. None disables it.

    Returns:
        IoU of shape (..., N, M).
    """
    return box_iou_aligned(boxes1[..., None, :], boxes2[..., None, :, :], eps=eps)


def box_iou_aligned(boxes1: Tensor, boxes2: Tensor, eps: float | None = None) -> Tensor:
    """Compute the IoU between aligned pairs of boxes.

    Args:
        boxes1: Boxes of shape (..., 4) in xyxy format.
        boxes2: Boxes of shape (..., 4) in xyxy format.
        eps: Lower bound for the denominator. None disables it.

    Returns:
        IoU of shape (...).
    """
    iou, _ = _iou_and_union(boxes1, boxes2, eps=eps)
    return iou


def generalized_box_iou(
    boxes1: Tensor, boxes2: Tensor, eps: float | None = None
) -> Tensor:
    """Compute the GIoU between all pairs of boxes.

    Args:
        boxes1: Boxes of shape (..., N, 4) in xyxy format.
        boxes2: Boxes of shape (..., M, 4) in xyxy format.
        eps: Lower bound for the denominators. None disables it.

    Returns:
        GIoU of shape (..., N, M).
    """
    return generalized_box_iou_aligned(
        boxes1[..., None, :], boxes2[..., None, :, :], eps=eps
    )


def generalized_box_iou_aligned(
    boxes1: Tensor, boxes2: Tensor, eps: float | None = None
) -> Tensor:
    """Compute the GIoU between aligned pairs of boxes.

    See https://giou.stanford.edu/

    Args:
        boxes1: Boxes of shape (..., 4) in xyxy format.
        boxes2: Boxes of shape (..., 4) in xyxy format.
        eps: Lower bound for the denominators. None disables it.

    Returns:
        GIoU of shape (...).
    """
    iou, union = _iou_and_union(boxes1, boxes2, eps=eps)

    lt = torch.min(boxes1[..., :2], boxes2[..., :2])
    rb = torch.max(boxes1[..., 2:], boxes2[..., 2:])

    wh = (rb - lt).clamp(min=0)
    area = wh[..., 0] * wh[..., 1]

    return iou - (area - union) / _clamp_min(area, eps)


def masks_to_boxes(masks):
    """Compute the bounding boxes around the provided masks

    The masks should be in format [N, H, W] where N is the number of masks, (H, W) are the spatial dimensions.

    Returns a [N, 4] tensors, with the boxes in xyxy format
    """
    if masks.numel() == 0:
        return torch.zeros((0, 4), device=masks.device)

    h, w = masks.shape[-2:]

    y = torch.arange(0, h, dtype=torch.float)
    x = torch.arange(0, w, dtype=torch.float)
    y, x = torch.meshgrid(y, x)

    x_mask = masks * x.unsqueeze(0)
    x_max = x_mask.flatten(1).max(-1)[0]
    x_min = x_mask.masked_fill(~(masks.bool()), 1e8).flatten(1).min(-1)[0]

    y_mask = masks * y.unsqueeze(0)
    y_max = y_mask.flatten(1).max(-1)[0]
    y_min = y_mask.masked_fill(~(masks.bool()), 1e8).flatten(1).min(-1)[0]

    return torch.stack([x_min, y_min, x_max, y_max], 1)


def _iou_and_union(
    boxes1: Tensor, boxes2: Tensor, eps: float | None
) -> tuple[Tensor, Tensor]:
    area1 = _box_area(boxes1)
    area2 = _box_area(boxes2)

    lt = torch.max(boxes1[..., :2], boxes2[..., :2])
    rb = torch.min(boxes1[..., 2:], boxes2[..., 2:])

    wh = (rb - lt).clamp(min=0)
    inter = wh[..., 0] * wh[..., 1]

    union = area1 + area2 - inter

    return inter / _clamp_min(union, eps), union


def _box_area(boxes: Tensor) -> Tensor:
    # box_area only supports inputs of shape (N, 4). It upcasts half precision.
    return box_area(boxes.reshape(-1, 4)).reshape(boxes.shape[:-1])


def _clamp_min(x: Tensor, eps: float | None) -> Tensor:
    return x if eps is None else x.clamp(min=eps)
