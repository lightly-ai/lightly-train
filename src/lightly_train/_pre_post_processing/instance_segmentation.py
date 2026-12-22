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

from lightly_train._pre_post_processing import tiling


def combine_instance_segmentation_tiles(
    pred_global: dict[str, Tensor],
    pred_tiles: dict[str, Tensor],
    nms_iou_threshold: float = 0.5,
    global_local_iou_threshold: float = 0.5,
) -> tuple[Tensor, Tensor, Tensor]:
    """Combine predictions from global and tiled instance segmentation views.

    Args:
        pred_global: dict with keys "labels", "masks", "scores". Masks must be
            full-image binary masks of shape (N, H, W).
        pred_tiles: dict with keys "labels", "masks", "scores". Masks must be
            stitched into full-image coordinates with shape (N, H, W).
        nms_iou_threshold: Mask IoU used in NMS of tiles predictions.
        global_local_iou_threshold: Mask IoU above which a tile mask is removed if
            it matches a global mask of same label.

    Returns:
        Filtered labels, masks, scores as a tuple.
    """
    return tiling.combine_tiles(
        pred_global=pred_global,
        pred_tiles=pred_tiles,
        key="masks",
        iou_fn=_mask_iou,
        nms_iou_threshold=nms_iou_threshold,
        global_local_iou_threshold=global_local_iou_threshold,
    )


def _mask_iou(masks1: Tensor, masks2: Tensor) -> Tensor:
    masks1_flat = masks1.flatten(1).bool()
    masks2_flat = masks2.flatten(1).bool()
    areas1 = masks1_flat.sum(dim=1)
    areas2 = masks2_flat.sum(dim=1)
    # Compute IoUs one row of masks1 at a time. Materializing the full
    # (N1, N2, H*W) intersection tensor at once can exhaust memory for many
    # full-resolution masks, so we bound peak memory to a single (N2, H*W) slice.
    ious = torch.zeros(
        masks1_flat.shape[0], masks2_flat.shape[0], device=masks1_flat.device
    )
    for i in range(masks1_flat.shape[0]):
        intersection = (masks1_flat[i] & masks2_flat).sum(dim=1)
        union = areas1[i] + areas2 - intersection
        ious[i] = torch.where(
            union > 0,
            intersection.float() / union.float(),
            torch.zeros_like(union, dtype=torch.float),
        )

    return ious
