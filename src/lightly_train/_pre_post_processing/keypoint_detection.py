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

from torch import Tensor
from torch.nn import Module
from typing_extensions import Self

from lightly_train._pre_post_processing.object_detection import (
    ObjectDetectionMetadata,
    select_top_queries,
)
from lightly_train._task_models.task_model_io import (
    BaseModelOutput,
    RowIndexableOutput,
)


@dataclass
class KeypointDetectionBatchOutput(BaseModelOutput):
    """Raw keypoint detection model output for a batch.

    Attributes:
        logits: Shape ``(B, num_queries, num_classes)``. Pre-sigmoid class logits.
        keypoints: Shape ``(B, num_queries, num_keypoints, 2)``. Normalized ``(x, y)``
            coordinates relative to the model input size.
    """

    logits: Tensor
    keypoints: Tensor


@dataclass
class KeypointDetectionPrediction(RowIndexableOutput):
    """Predictions for one image in original-image coordinates.

    Attributes:
        labels: Shape ``(N,)``, ``int64``. Predicted class index per instance.
        keypoints: Shape ``(N, num_keypoints, 2)``. ``(x, y)`` coordinates in
            original-image pixels. Can lie outside of the image.
        scores: Shape ``(N,)``. Confidence score in ``[0, 1]`` per instance.

    Supports row filtering, which returns a new prediction::

        kept = prediction[prediction.scores > 0.5]
        people = prediction[prediction.labels == 0]

    ``len(prediction)`` is the number of fields. Use :attr:`num_instances` instead.
    """

    labels: Tensor
    keypoints: Tensor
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
            labels=mapping[self.labels], keypoints=self.keypoints, scores=self.scores
        )


class KeypointDetectionPostprocessor(Module):
    """Decode raw keypoint detection outputs into typed per-image predictions."""

    internal_class_to_class: Tensor

    def __init__(
        self, *, num_top_queries: int, internal_class_to_class: Tensor
    ) -> None:
        super().__init__()
        self.num_top_queries = num_top_queries
        self.register_buffer(
            "internal_class_to_class", internal_class_to_class, persistent=False
        )

    def postprocess(
        self,
        raw: KeypointDetectionBatchOutput,
        metadata: Sequence[ObjectDetectionMetadata],
        threshold: float,
    ) -> list[KeypointDetectionPrediction]:
        """Decode raw outputs into one prediction per image.

        Args:
            raw: Raw model output.
            metadata: Per-image metadata as returned by the preprocessor.
            threshold: Instances with a score <= threshold are discarded.
        """
        predictions = decode_keypoint_detection_output(
            raw=raw,
            target_sizes=[(item.orig_w, item.orig_h) for item in metadata],
            num_top_queries=self.num_top_queries,
        )
        return [
            prediction[prediction.scores > threshold].map_labels(
                self.internal_class_to_class
            )
            for prediction in predictions
        ]


def decode_keypoint_detection_output(
    *,
    raw: KeypointDetectionBatchOutput,
    target_sizes: Sequence[tuple[int, int]],
    num_top_queries: int,
) -> list[KeypointDetectionPrediction]:
    """Decode raw outputs into the top-scoring ``(query, class)`` pairs per image.

    Args:
        raw: Raw model output.
        target_sizes: ``(width, height)`` per image. Keypoints are scaled to this size.
        num_top_queries: Number of ``(query, class)`` pairs selected per image.

    Returns:
        One prediction per image with internal class ids.
    """
    scores, labels, query_index = select_top_queries(
        logits=raw.logits, num_top_queries=num_top_queries
    )
    return [
        KeypointDetectionPrediction(
            labels=labels[row],
            keypoints=raw.keypoints[row][query_index[row]]
            * raw.keypoints.new_tensor(size),
            scores=scores[row],
        )
        for row, size in enumerate(target_sizes)
    ]
