#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

import math

import pytest
import torch
from torch import Tensor

from lightly_train._pre_post_processing.object_detection import ObjectDetectionMetadata
from lightly_train._pre_post_processing.oriented_object_detection import (
    OrientedObjectDetectionBatchOutput,
    OrientedObjectDetectionPostprocessor,
    OrientedObjectDetectionPrediction,
    decode_oriented_object_detection_output,
)


def _create_raw(boxes: list[list[float]]) -> OrientedObjectDetectionBatchOutput:
    """Returns one image where query i has label i and a score that decreases with i."""
    logits = torch.full((len(boxes), len(boxes)), -10.0)
    logits.fill_diagonal_(2.0)
    logits -= torch.arange(len(boxes))[:, None]
    return OrientedObjectDetectionBatchOutput(
        logits=logits[None], boxes=torch.tensor([boxes])
    )


class TestOrientedObjectDetectionPrediction:
    def test_map_labels(self) -> None:
        prediction = OrientedObjectDetectionPrediction(
            labels=torch.tensor([1, 0]), bboxes=torch.rand(2, 5), scores=torch.rand(2)
        )

        mapped = prediction.map_labels(torch.tensor([3, 7]))

        assert mapped.labels.tolist() == [7, 3]
        assert mapped.num_detections == 2


class TestOrientedObjectDetectionPostprocessor:
    def test_postprocess(self) -> None:
        postprocessor = OrientedObjectDetectionPostprocessor(
            image_size=(100, 100),
            num_top_queries=2,
            internal_class_to_class=torch.tensor([4, 9]),
        )
        raw = _create_raw([[0.5, 0.5, 0.4, 0.2, 0.25], [0.2, 0.2, 0.1, 0.1, 0.0]])

        (prediction,) = postprocessor.postprocess(
            raw=raw,
            metadata=[ObjectDetectionMetadata(orig_h=200, orig_w=200)],
            threshold=0.8,
        )

        assert prediction.labels.tolist() == [4]
        _assert_boxes_close(prediction.bboxes, [[100, 100, 80, 40, math.pi / 4]])


@pytest.mark.parametrize(
    "image_size, target_size, box, expected",
    [
        # The shorter side comes first.
        (
            (100, 100),
            (100, 100),
            [0.5, 0.5, 0.2, 0.4, 0.25],
            [50, 50, 40, 20, 0.75 * math.pi],
        ),
        # Sizes are relative to the longer side.
        ((100, 200), (200, 100), [0.5, 0.5, 0.4, 0.1, 0.5], [100, 50, 80, 20, 0.5]),
        ((200, 100), (100, 200), [0.5, 0.5, 0.8, 0.1, 0.5], [50, 100, 160, 20, 0.5]),
        (
            (100, 200),
            (200, 100),
            [0.5, 0.5, 0.4, 0.1, 0.25],
            [100, 50, 80, 20, 0.25 * math.pi],
        ),
        # The image was stretched to twice its height.
        ((200, 200), (200, 100), [0.5, 0.5, 0.4, 0.1, 0.0], [100, 50, 80, 10, 0.0]),
        ((200, 200), (200, 100), [0.5, 0.5, 0.4, 0.1, 0.5], [100, 50, 40, 20, 0.5]),
    ],
)
def test_decode_oriented_object_detection_output(
    image_size: tuple[int, int],
    target_size: tuple[int, int],
    box: list[float],
    expected: list[float],
) -> None:
    if expected[4] == 0.5:
        expected = [*expected[:4], math.pi / 2]

    (prediction,) = decode_oriented_object_detection_output(
        raw=_create_raw([box]),
        image_size=image_size,
        target_sizes=[target_size],
        num_top_queries=1,
    )

    _assert_boxes_close(prediction.bboxes, [expected])


def _assert_boxes_close(boxes: Tensor, expected: list[list[float]]) -> None:
    torch.testing.assert_close(boxes, torch.tensor(expected), atol=1e-3, rtol=1e-5)
