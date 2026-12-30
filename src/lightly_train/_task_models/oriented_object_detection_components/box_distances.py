#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

import torch
from torch import Tensor

from lightly_train._metrics.oriented_box_iou import get_oriented_box_corners

# Keeps the distributions of tiny boxes invertible.
_VARIANCE_EPS = 1e-8


def get_kld_loss(boxes: Tensor, target_boxes: Tensor) -> Tensor:
    """Kullback-Leibler divergence between boxes modeled as Gaussian distributions.

    The divergence is mapped to [0, 1), see https://arxiv.org/abs/2106.01883. The loss is
    the same for boxes that are rotated by pi or that have w, h, and the angle swapped.

    Args:
        boxes:
            Shape ``(*, 5)`` with ``(cx, cy, w, h, angle)`` coordinates. All lengths
            must have the same unit. Angle is in radians.
        target_boxes: Same format. Must be broadcastable with ``boxes``.

    Returns:
        Tensor with shape ``(*,)``.
    """
    x, y, w, h, angle = boxes.unbind(dim=-1)
    target_x, target_y, target_w, target_h, target_angle = target_boxes.unbind(dim=-1)
    # Variances along the sides of each box.
    var_w, var_h = (w / 2) ** 2 + _VARIANCE_EPS, (h / 2) ** 2 + _VARIANCE_EPS
    target_var_w = (target_w / 2) ** 2 + _VARIANCE_EPS
    target_var_h = (target_h / 2) ** 2 + _VARIANCE_EPS

    # Target relative to the predicted box and along its sides.
    dx, dy = target_x - x, target_y - y
    cos, sin = angle.cos(), angle.sin()
    offset_w, offset_h = cos * dx + sin * dy, cos * dy - sin * dx
    cos2 = (target_angle - angle).cos() ** 2
    projected_var_w = target_var_w * cos2 + target_var_h * (1 - cos2)
    projected_var_h = target_var_w * (1 - cos2) + target_var_h * cos2

    log_volume_ratio = (
        var_w.log() + var_h.log() - target_var_w.log() - target_var_h.log()
    )
    divergence = 0.5 * (
        (offset_w**2 + projected_var_w) / var_w
        + (offset_h**2 + projected_var_h) / var_h
        + log_volume_ratio
        - 2
    )
    # Can be slightly negative because of rounding.
    loss: Tensor = 1 - 1 / (1 + divergence.clamp(min=0).log1p())
    return loss


def get_hausdorff_distance(boxes: Tensor, target_boxes: Tensor) -> Tensor:
    """Hausdorff distance between the corners of the boxes.

    This is the largest distance from a corner of one box to the closest corner of the
    other box. It does not depend on the order of the corners.

    Args:
        boxes: See :func:`get_kld_loss`.
        target_boxes: See :func:`get_kld_loss`.

    Returns:
        Tensor with shape ``(*,)`` in the unit of the boxes.
    """
    corners = get_oriented_box_corners(boxes)[..., :, None, :]
    target_corners = get_oriented_box_corners(target_boxes)[..., None, :, :]
    distances = (corners - target_corners).square().sum(dim=-1)
    farthest = torch.maximum(
        distances.amin(dim=-1).amax(dim=-1), distances.amin(dim=-2).amax(dim=-1)
    )
    return farthest.sqrt()
