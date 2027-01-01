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

from lightly_train.types import KeypointDetectionBatch


@dataclass(frozen=True)
class KeypointTargets:
    """Ground truth instances of an image.

    Attributes:
        labels: Shape ``(T,)``. Internal class ids.
        boxes: Shape ``(T, 4)``. Normalized ``cxcywh`` boxes.
        keypoints: Shape ``(T, num_keypoints, 2)``. Normalized ``(x, y)`` coordinates.
        is_labeled: Shape ``(T, num_keypoints)``. 1.0 for labeled keypoints, else 0.0.
        areas: Shape ``(T,)``. Instance areas relative to the image area.
    """

    labels: Tensor
    boxes: Tensor
    keypoints: Tensor
    is_labeled: Tensor
    areas: Tensor

    def __len__(self) -> int:
        return len(self.labels)

    def select(self, index: Tensor) -> KeypointTargets:
        """Returns the instances at the given indices or boolean mask."""
        return KeypointTargets(
            labels=self.labels[index],
            boxes=self.boxes[index],
            keypoints=self.keypoints[index],
            is_labeled=self.is_labeled[index],
            areas=self.areas[index],
        )


def get_keypoint_targets(batch: KeypointDetectionBatch) -> list[KeypointTargets]:
    """Returns the targets per image without instances that have no labeled keypoint."""
    targets = []
    for labels, boxes, keypoints, visibility, areas in zip(
        batch["classes"],
        batch["bboxes"],
        batch["keypoints"],
        batch["keypoint_visibility"],
        batch["areas"],
    ):
        is_labeled = visibility > 0
        targets.append(
            KeypointTargets(
                labels=labels,
                boxes=boxes,
                keypoints=keypoints,
                is_labeled=is_labeled.to(keypoints),
                areas=areas,
            ).select(is_labeled.any(dim=1))
        )
    return targets


def concatenate_targets(targets: Sequence[KeypointTargets]) -> KeypointTargets:
    return KeypointTargets(
        labels=torch.cat([target.labels for target in targets]),
        boxes=torch.cat([target.boxes for target in targets]),
        keypoints=torch.cat([target.keypoints for target in targets]),
        is_labeled=torch.cat([target.is_labeled for target in targets]),
        areas=torch.cat([target.areas for target in targets]),
    )
