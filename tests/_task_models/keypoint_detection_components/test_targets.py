#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

import torch

from lightly_train._task_models.keypoint_detection_components.targets import (
    concatenate_targets,
    get_keypoint_targets,
)
from lightly_train.types import KeypointDetectionBatch


def _create_batch() -> KeypointDetectionBatch:
    return {
        "image_path": ["a.jpg", "b.jpg"],
        "image": torch.zeros(2, 3, 32, 32),
        "bboxes": [torch.rand(3, 4), torch.zeros(0, 4)],
        "classes": [torch.tensor([0, 1, 2]), torch.zeros(0, dtype=torch.long)],
        "keypoints": [torch.rand(3, 2, 2), torch.zeros(0, 2, 2)],
        "keypoint_visibility": [
            torch.tensor([[0, 1], [0, 0], [2, 2]]),
            torch.zeros(0, 2, dtype=torch.long),
        ],
        "areas": [torch.tensor([0.1, 0.2, 0.3]), torch.zeros(0)],
        "original_size": [(32, 32), (32, 32)],
    }


def test_get_keypoint_targets__drops_unlabeled_instances() -> None:
    batch = _create_batch()

    targets = get_keypoint_targets(batch)

    assert [len(target) for target in targets] == [2, 0]
    assert targets[0].labels.tolist() == [0, 2]
    assert targets[0].is_labeled.tolist() == [[0.0, 1.0], [1.0, 1.0]]
    assert torch.equal(targets[0].keypoints, batch["keypoints"][0][[0, 2]])
    assert torch.equal(targets[0].areas, batch["areas"][0][[0, 2]])


def test_concatenate_targets() -> None:
    targets = get_keypoint_targets(_create_batch())

    target = concatenate_targets([targets[1], targets[0], targets[0]])

    assert target.labels.tolist() == [0, 2, 0, 2]
    assert target.keypoints.shape == (4, 2, 2)
