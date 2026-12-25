#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor
from typing_extensions import Self

from lightly_train import _torch_helpers
from lightly_train._task_models.task_model_io import RowIndexableOutput


@dataclass
class InstanceSegmentationPrediction(RowIndexableOutput):
    """Predictions for one image in original-image coordinates.

    Attributes:
        labels: Shape ``(N,)``, ``int64``. Predicted class index per instance.
        masks: Shape ``(N, H, W)``, ``bool``. Full-image binary mask per instance.
        scores: Shape ``(N,)``. Confidence score in ``[0, 1]`` per instance.
    """

    labels: Tensor
    masks: Tensor
    scores: Tensor

    def apply_nms(self, iou_threshold: float) -> Self:
        """Return the instances surviving class-aware non-maximum suppression.

        Instances are sorted by decreasing score. Same result as greedy NMS on mask
        IoU.
        """
        keep = _class_aware_nms(
            ious=_mask_iou(self.masks, self.masks),
            labels=self.labels,
            scores=self.scores,
            iou_threshold=iou_threshold,
        )
        return self[keep]

    def drop_overlapping_predictions(
        self, other: InstanceSegmentationPrediction, iou_threshold: float
    ) -> Self:
        """Drop instances that overlap a same-label instance in ``other``.

        Args:
            other: The instances to compare against. Never modified.
            iou_threshold:
                Mask IoU above which an instance is dropped if ``other`` holds an
                instance of the same label.
        """
        ious = _mask_iou(self.masks, other.masks)
        # The same-label check must be applied before reducing over ``other``:
        # reducing first (e.g. via the single max-IoU mask) would miss a same-label
        # overlap that is not the strongest one.
        same_label = self.labels[:, None] == other.labels[None, :]
        overlaps_same_label = (same_label & (ious > iou_threshold)).any(dim=1)
        return self[~overlaps_same_label]

    @classmethod
    def concat(cls, predictions: Sequence[InstanceSegmentationPrediction]) -> Self:
        """Concatenate several single-image predictions into one, in the given order."""
        return cls(
            labels=torch.cat([prediction.labels for prediction in predictions], dim=0),
            masks=torch.cat([prediction.masks for prediction in predictions], dim=0),
            scores=torch.cat([prediction.scores for prediction in predictions], dim=0),
        )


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
    global_prediction = InstanceSegmentationPrediction(**pred_global)
    tile_prediction = (
        InstanceSegmentationPrediction(**pred_tiles)
        .apply_nms(nms_iou_threshold)
        .drop_overlapping_predictions(global_prediction, global_local_iou_threshold)
    )
    merged = InstanceSegmentationPrediction.concat([global_prediction, tile_prediction])
    return merged.labels, merged.masks, merged.scores


def _mask_iou(masks1: Tensor, masks2: Tensor) -> Tensor:
    """Returns the (N1, N2) IoU matrix between two sets of binary masks."""
    # float32 counts pixels exactly up to 2**24 per mask. Autocast would run the
    # matmul in fp16/bf16, which miscounts large masks.
    masks1_flat = masks1.flatten(1).float()
    masks2_flat = masks2.flatten(1).float()
    with _torch_helpers.autocast_disabled(masks1.device.type):
        intersection = masks1_flat @ masks2_flat.T
    union = (
        masks1_flat.sum(dim=1)[:, None] + masks2_flat.sum(dim=1)[None, :] - intersection
    )
    # intersection is 0 wherever union is 0.
    return intersection / union.clamp(min=1)


def _class_aware_nms(
    ious: Tensor,
    labels: Tensor,
    scores: Tensor,
    iou_threshold: float,
) -> Tensor:
    """Returns indices of kept predictions sorted by decreasing score.

    Cluster-NMS (https://arxiv.org/abs/2005.03572): same result as greedy NMS, with
    one matrix step per round instead of one step per prediction. The number of
    rounds is the length of the longest suppression chain.
    """
    order = scores.argsort(descending=True)
    ious = ious[order][:, order]
    labels = labels[order]
    # suppresses[i, j]: higher-scoring prediction i suppresses j if i is kept.
    suppresses = ((labels[:, None] == labels[None, :]) & (ious > iou_threshold)).triu(
        diagonal=1
    )
    keep = torch.ones(len(order), dtype=torch.bool, device=scores.device)
    while True:
        new_keep = ~(suppresses & keep[:, None]).any(dim=0)
        if torch.equal(new_keep, keep):
            break
        keep = new_keep
    return order[keep]
