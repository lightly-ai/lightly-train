#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

import pytest
import torch
from torch import Tensor

from lightly_train._pre_post_processing import keypoint_detection
from lightly_train._pre_post_processing.keypoint_detection import (
    KeypointDetectionBatchOutput,
    KeypointDetectionPostprocessor,
)
from lightly_train._pre_post_processing.object_detection import ObjectDetectionMetadata


@pytest.fixture()
def raw() -> KeypointDetectionBatchOutput:
    # Two images, three queries, two classes, one keypoint.
    logits = torch.full((2, 3, 2), -10.0)
    logits[0, 2, 1] = 3.0
    logits[0, 0, 0] = 1.0
    logits[1, 1, 0] = 2.0
    keypoints = torch.zeros(2, 3, 1, 2)
    keypoints[0, 2, 0] = torch.tensor([0.5, 0.25])
    keypoints[0, 0, 0] = torch.tensor([1.0, 1.5])
    keypoints[1, 1, 0] = torch.tensor([0.1, 0.2])
    return KeypointDetectionBatchOutput(logits=logits, keypoints=keypoints)


def test_decode_keypoint_detection_output(raw: KeypointDetectionBatchOutput) -> None:
    first, second = keypoint_detection.decode_keypoint_detection_output(
        raw=raw, target_sizes=[(100, 200), (10, 10)], num_top_queries=2
    )

    assert first.labels.tolist() == [1, 0]
    torch.testing.assert_close(first.scores, torch.tensor([3.0, 1.0]).sigmoid())
    # Coordinates are (x, y) and not clipped to the image.
    torch.testing.assert_close(
        first.keypoints, torch.tensor([[[50.0, 50.0]], [[100.0, 300.0]]])
    )
    assert second.num_instances == 2
    torch.testing.assert_close(second.keypoints[0], torch.tensor([[1.0, 2.0]]))


class TestKeypointDetectionPostprocessor:
    def test_postprocess(self, raw: KeypointDetectionBatchOutput) -> None:
        postprocessor = KeypointDetectionPostprocessor(
            num_top_queries=3, internal_class_to_class=torch.tensor([4, 7])
        )

        first, second = postprocessor.postprocess(
            raw=raw,
            metadata=[
                ObjectDetectionMetadata(orig_h=200, orig_w=100, tiling=None),
                ObjectDetectionMetadata(orig_h=10, orig_w=10, tiling=None),
            ],
            threshold=0.5,
        )

        assert first.labels.tolist() == [7, 4]
        torch.testing.assert_close(
            first.keypoints, torch.tensor([[[50.0, 50.0]], [[100.0, 300.0]]])
        )
        assert second.labels.tolist() == [4]

    def test_postprocess__no_instances(self, raw: KeypointDetectionBatchOutput) -> None:
        postprocessor = KeypointDetectionPostprocessor(
            num_top_queries=3, internal_class_to_class=torch.tensor([4, 7])
        )
        metadata = [ObjectDetectionMetadata(orig_h=8, orig_w=8, tiling=None)] * 2

        for prediction in postprocessor.postprocess(raw, metadata, threshold=1.0):
            assert prediction.num_instances == 0
            assert _shape(prediction.keypoints) == (0, 1, 2)


def _shape(x: Tensor) -> tuple[int, ...]:
    return tuple(x.shape)
