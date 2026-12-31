#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import Module
from typing_extensions import Self

from lightly_train._data import yolo_helpers
from lightly_train._pre_post_processing.object_detection import (
    ObjectDetectionMetadata,
    select_top_queries,
)
from lightly_train._task_models.task_model_io import (
    BaseModelOutput,
    RowIndexableOutput,
)


@dataclass
class OrientedObjectDetectionBatchOutput(BaseModelOutput):
    """Raw oriented object detection model output for a batch.

    Attributes:
        logits: Shape ``(B, num_queries, num_classes)``. Pre-sigmoid class logits.
        boxes: Shape ``(B, num_queries, 5)``. ``(cx, cy, w, h, angle)`` boxes with
            values in ``[0, 1]``. ``cx`` and ``cy`` are relative to the model input
            width and height, ``w`` and ``h`` to its longer side. ``angle`` is the
            direction of ``w`` divided by pi, clockwise in the image.
    """

    logits: Tensor
    boxes: Tensor


@dataclass
class OrientedObjectDetectionPrediction(RowIndexableOutput):
    """Predictions for one image in original-image coordinates.

    Attributes:
        labels: Shape ``(N,)``, ``int64``. Predicted class index per detection.
        bboxes: Shape ``(N, 5)``. ``(cx, cy, w, h, angle)`` boxes in original-image
            pixels with ``w >= h``. ``angle`` is the direction of ``w`` in radians,
            clockwise in the image, in ``[0, pi)``.
        scores: Shape ``(N,)``. Confidence score in ``[0, 1]`` per detection.

    Supports row filtering, which returns a new prediction::

        kept = prediction[prediction.scores > 0.5]
        ships = prediction[prediction.labels == 1]

    ``len(prediction)`` is the number of fields. Use :attr:`num_detections` instead.
    """

    labels: Tensor
    bboxes: Tensor
    scores: Tensor

    @property
    def num_detections(self) -> int:
        """Number of detections ``N``."""
        return self.num_rows

    def map_labels(self, mapping: Tensor) -> Self:
        """Return a prediction with each label replaced by ``mapping[label]``.

        Args:
            mapping: Shape ``(num_classes,)``, ``int64``. Class id for each internal
                class id.
        """
        return type(self)(
            labels=mapping[self.labels], bboxes=self.bboxes, scores=self.scores
        )


class OrientedObjectDetectionPostprocessor(Module):
    """Decode raw oriented object detection outputs into per-image predictions."""

    internal_class_to_class: Tensor

    def __init__(
        self,
        *,
        image_size: tuple[int, int],
        num_top_queries: int,
        internal_class_to_class: Tensor,
    ) -> None:
        super().__init__()
        self.image_size = image_size
        self.num_top_queries = num_top_queries
        self.register_buffer(
            "internal_class_to_class", internal_class_to_class, persistent=False
        )

    def postprocess(
        self,
        raw: OrientedObjectDetectionBatchOutput,
        metadata: Sequence[ObjectDetectionMetadata],
        threshold: float,
    ) -> list[OrientedObjectDetectionPrediction]:
        """Decode raw outputs into one prediction per image.

        Args:
            raw: Raw model output.
            metadata: Per-image metadata as returned by the preprocessor.
            threshold: Detections with a score <= threshold are discarded.
        """
        predictions = decode_oriented_object_detection_output(
            raw=raw,
            image_size=self.image_size,
            target_sizes=[(item.orig_w, item.orig_h) for item in metadata],
            num_top_queries=self.num_top_queries,
        )
        return [
            prediction[prediction.scores > threshold].map_labels(
                self.internal_class_to_class
            )
            for prediction in predictions
        ]


def decode_oriented_object_detection_output(
    *,
    raw: OrientedObjectDetectionBatchOutput,
    image_size: tuple[int, int],
    target_sizes: Sequence[tuple[int, int]],
    num_top_queries: int,
) -> list[OrientedObjectDetectionPrediction]:
    """Decode raw outputs into the top-scoring ``(query, class)`` pairs per image.

    Args:
        raw: Raw model output.
        image_size: ``(height, width)`` of the model input.
        target_sizes: ``(width, height)`` per image. Boxes are scaled to this size.
        num_top_queries: Number of ``(query, class)`` pairs selected per image.

    Returns:
        One prediction per image with internal class ids.
    """
    scores, labels, query_index = select_top_queries(
        logits=raw.logits, num_top_queries=num_top_queries
    )
    height, width = image_size
    longer_side = max(height, width)
    # float64 because pixel coordinates are not precise in half precision.
    boxes = raw.boxes.detach().cpu().double()
    boxes = boxes * boxes.new_tensor([width, height, longer_side, longer_side, math.pi])
    query_index = query_index.cpu()
    predictions = []
    for row, (target_width, target_height) in enumerate(target_sizes):
        # Scaling the sides of the image differently does not preserve rectangles.
        corners = _get_corners(boxes[row][query_index[row]])
        corners = corners * corners.new_tensor(
            [target_width / width, target_height / height]
        )
        bboxes = yolo_helpers.oriented_bbox_from_corners(corners.flatten(1).numpy())
        predictions.append(
            OrientedObjectDetectionPrediction(
                labels=labels[row],
                bboxes=torch.from_numpy(bboxes).float().to(labels.device),
                scores=scores[row],
            )
        )
    return predictions


def _get_corners(boxes: Tensor) -> Tensor:
    """Returns the corners of (cx, cy, w, h, angle) boxes with shape (N, 4, 2)."""
    cos, sin = boxes[:, 4].cos(), boxes[:, 4].sin()
    half_w = torch.stack([cos, sin], dim=-1) * boxes[:, 2:3] / 2
    half_h = torch.stack([-sin, cos], dim=-1) * boxes[:, 3:4] / 2
    offsets = [-half_w - half_h, half_w - half_h, half_w + half_h, half_h - half_w]
    return boxes[:, None, :2] + torch.stack(offsets, dim=1)
