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
import torch.nn.functional as F
from torch import Tensor
from torch.nn import Module
from torchvision.ops import box_convert, masks_to_boxes
from typing_extensions import Self

from lightly_train import _torch_helpers
from lightly_train._pre_post_processing.object_detection import (
    ObjectDetectionMetadata,
    ObjectDetectionTiling,
    select_top_queries,
)
from lightly_train._pre_post_processing.tiling import same_label_overlaps
from lightly_train._task_models.task_model_io import (
    BaseModelOutput,
    RowIndexableOutput,
)


@dataclass
class InstanceSegmentationBatchOutput(BaseModelOutput):
    """Raw instance segmentation model output for a batch.

    Attributes:
        logits: Shape ``(B, num_queries, num_classes)``. Pre-sigmoid class logits.
        boxes: Shape ``(B, num_queries, 4)``. Normalized ``cxcywh`` boxes relative to
            the model input size.
        mask_logits: Shape ``(B, num_queries, H_mask, W_mask)``. Pre-sigmoid mask
            logits, covering the full model input.

    ``B`` counts model input rows. With SAHI, one image has one global row plus one
    row per tile.
    """

    logits: Tensor
    boxes: Tensor
    mask_logits: Tensor


@dataclass
class InstanceMaskPrediction(RowIndexableOutput):
    """Masks for one image in original-image coordinates.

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
        self, other: InstanceMaskPrediction, iou_threshold: float
    ) -> Self:
        """Drop instances that overlap a same-label instance in ``other``.

        Args:
            other: The instances to compare against. Never modified.
            iou_threshold:
                Mask IoU above which an instance is dropped if ``other`` holds an
                instance of the same label.
        """
        ious = _mask_iou(self.masks, other.masks)
        return self[
            ~same_label_overlaps(self.labels, other.labels, ious, iou_threshold)
        ]


@dataclass
class InstanceSegmentationPrediction(RowIndexableOutput):
    """Predictions for one image in original-image coordinates.

    Attributes:
        labels: Shape ``(N,)``, ``int64``. Predicted class index per instance.
        bboxes: Shape ``(N, 4)``. ``xyxy`` boxes in original-image pixel coordinates.
        masks: Shape ``(N, H, W)``, ``bool``. Full-image binary mask per instance.
        scores: Shape ``(N,)``. Confidence score in ``[0, 1]`` per instance.

    Supports row filtering, which returns a new prediction::

        kept = prediction[prediction.scores > 0.5]
        cats = prediction[prediction.labels == 17]

    ``len(prediction)`` is the number of fields. Use :attr:`num_instances` instead.
    """

    labels: Tensor
    bboxes: Tensor
    masks: Tensor
    scores: Tensor

    @property
    def num_instances(self) -> int:
        """Number of instances ``N``."""
        return self.num_rows

    def map_labels(self, mapping: Tensor) -> Self:
        """Return a prediction with each label replaced by ``mapping[label]``.

        Args:
            mapping: Shape ``(num_classes,)``, ``int64``. Class id for each internal
                class id.
        """
        return type(self)(
            labels=mapping[self.labels],
            bboxes=self.bboxes,
            masks=self.masks,
            scores=self.scores,
        )


def decode_instance_segmentation_output(
    *,
    raw: InstanceSegmentationBatchOutput,
    target_sizes: Sequence[tuple[int, int]],
    num_top_queries: int,
    threshold: float | None = None,
) -> list[InstanceSegmentationPrediction]:
    """Decode raw outputs into the top-scoring ``(query, class)`` pairs per row.

    Args:
        raw: Raw model output.
        target_sizes:
            ``(width, height)`` per row. Boxes and masks are scaled to this size.
        num_top_queries: Number of ``(query, class)`` pairs selected per row.
        threshold:
            Instances with a score <= threshold are discarded. If None, all selected
            pairs are kept.

    Returns:
        One prediction per row with internal class ids.
    """
    scores, labels, query_index = select_top_queries(
        logits=raw.logits, num_top_queries=num_top_queries
    )
    predictions = []
    for row, (width, height) in enumerate(target_sizes):
        row_scores, row_labels, row_index = scores[row], labels[row], query_index[row]
        if threshold is not None:
            # Filter before resizing. Full-size masks are large.
            keep = row_scores > threshold
            row_scores, row_labels = row_scores[keep], row_labels[keep]
            row_index = row_index[keep]
        bboxes = box_convert(raw.boxes[row][row_index], in_fmt="cxcywh", out_fmt="xyxy")
        masks = F.interpolate(
            raw.mask_logits[row][row_index].unsqueeze(1),
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        ).squeeze(1)
        predictions.append(
            InstanceSegmentationPrediction(
                labels=row_labels,
                bboxes=bboxes * bboxes.new_tensor([width, height, width, height]),
                masks=masks > 0.0,
                scores=row_scores,
            )
        )
    return predictions


def merge_instance_segmentation_tiles(
    rows: Sequence[InstanceSegmentationPrediction],
    *,
    tiling: ObjectDetectionTiling,
    image_size: tuple[int, int],
) -> InstanceSegmentationPrediction:
    """Merge the rows of one tiled image into a single prediction.

    - Row 0 is the global view, rows ``1:`` are the tiles.
    - Class-aware mask NMS on tile instances.
    - Tile instances that overlap a global instance of the same label are dropped.
    - Instances with an empty mask are dropped.
    - Boxes are the tight bounding boxes of the merged masks.

    Args:
        rows: Predictions per row, in row coordinates.
        tiling: Tiling record from the image's metadata.
        image_size: ``(height, width)`` of the original image.
    """
    global_row, tile_rows = rows[0], rows[1:]
    tiles = InstanceMaskPrediction.concat(
        [
            InstanceMaskPrediction(
                labels=row.labels,
                masks=_paste_masks(row.masks, xy=(x, y), image_size=image_size),
                scores=row.scores,
            )
            for row, (x, y) in zip(tile_rows, tiling.coordinates.tolist())
        ]
    )
    labels, masks, scores = combine_instance_segmentation_tiles(
        pred_global={
            "labels": global_row.labels,
            "masks": global_row.masks,
            "scores": global_row.scores,
        },
        pred_tiles=dict(tiles),
        nms_iou_threshold=tiling.nms_iou_threshold,
        global_local_iou_threshold=tiling.global_local_iou_threshold,
    )
    # masks_to_boxes fails for empty masks.
    non_empty = masks.flatten(1).any(dim=1)
    masks = masks[non_empty]
    return InstanceSegmentationPrediction(
        labels=labels[non_empty],
        bboxes=masks_to_boxes(masks),
        masks=masks,
        scores=scores[non_empty],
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
    global_prediction = InstanceMaskPrediction(**pred_global)
    tile_prediction = (
        InstanceMaskPrediction(**pred_tiles)
        .apply_nms(nms_iou_threshold)
        .drop_overlapping_predictions(global_prediction, global_local_iou_threshold)
    )
    merged = InstanceMaskPrediction.concat([global_prediction, tile_prediction])
    return merged.labels, merged.masks, merged.scores


class InstanceSegmentationPostprocessor(Module):
    """Decode raw instance segmentation outputs into typed per-image predictions.

    - :meth:`postprocess_batch` runs on a batch of model input rows: top-k selection,
      score thresholding, and rescaling of boxes and masks.
    - :meth:`postprocess_image` runs per image: merging of tiles and class id mapping.

    :meth:`postprocess` spans both and returns one prediction per image.
    """

    internal_class_to_class: Tensor

    def __init__(
        self,
        *,
        num_top_queries: int,
        internal_class_to_class: Tensor,
    ) -> None:
        super().__init__()
        self.num_top_queries = num_top_queries
        self.register_buffer(
            "internal_class_to_class", internal_class_to_class, persistent=False
        )

    def postprocess_batch(
        self,
        raw: InstanceSegmentationBatchOutput,
        row_sizes: Sequence[tuple[int, int]],
        threshold: float,
    ) -> list[InstanceSegmentationPrediction]:
        """Decode raw outputs into one prediction per row with internal class ids.

        Args:
            raw: Raw model output.
            row_sizes: ``(width, height)`` each row is scaled to.
            threshold: Instances with a score <= threshold are discarded.
        """
        return decode_instance_segmentation_output(
            raw=raw,
            target_sizes=row_sizes,
            num_top_queries=self.num_top_queries,
            threshold=threshold,
        )

    def postprocess_image(
        self,
        rows: Sequence[InstanceSegmentationPrediction],
        metadata: ObjectDetectionMetadata,
    ) -> InstanceSegmentationPrediction:
        """Merge tiles and map class ids for one image.

        Args:
            rows: The ``metadata.num_rows`` rows belonging to a single image.
            metadata: The image's metadata as returned by the preprocessor.
        """
        if metadata.tiling is None:
            prediction = rows[0]
        else:
            prediction = merge_instance_segmentation_tiles(
                rows,
                tiling=metadata.tiling,
                image_size=(metadata.orig_h, metadata.orig_w),
            )
        return prediction.map_labels(self.internal_class_to_class)

    def postprocess(
        self,
        raw: InstanceSegmentationBatchOutput,
        metadata: Sequence[ObjectDetectionMetadata],
        threshold: float,
    ) -> list[InstanceSegmentationPrediction]:
        """Run :meth:`postprocess_batch` and :meth:`postprocess_image` per image.

        Args:
            raw: Raw model output for all rows in the batch.
            metadata: Per-image metadata as returned by the preprocessor.
            threshold: Instances with a score <= threshold are discarded.
        """
        row_sizes = [size for item in metadata for size in item.row_sizes]
        rows = self.postprocess_batch(raw, row_sizes, threshold)
        return self.postprocess_images(rows, metadata)

    def postprocess_images(
        self,
        rows: Sequence[InstanceSegmentationPrediction],
        metadata: Sequence[ObjectDetectionMetadata],
    ) -> list[InstanceSegmentationPrediction]:
        """Run :meth:`postprocess_image` on the rows of every image."""
        predictions = []
        start = 0
        for item in metadata:
            end = start + item.num_rows
            predictions.append(self.postprocess_image(rows[start:end], item))
            start = end
        return predictions


def _paste_masks(
    masks: Tensor, *, xy: tuple[int, int], image_size: tuple[int, int]
) -> Tensor:
    """Paste ``(N, h, w)`` masks into empty full-image masks at offset ``xy``.

    Mask areas outside of the image are cut off.
    """
    x, y = xy
    height, width = image_size
    masks = masks[:, : height - y, : width - x]
    full_masks = masks.new_zeros((masks.shape[0], height, width))
    full_masks[:, y : y + masks.shape[1], x : x + masks.shape[2]] = masks
    return full_masks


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
