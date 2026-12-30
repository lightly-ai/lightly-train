#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

import math
from dataclasses import dataclass

from torch import Tensor

from lightly_train.types import OrientedObjectDetectionBatch


@dataclass(frozen=True)
class OrientedTargets:
    """Ground truth boxes of an image.

    Attributes:
        labels: Shape ``(T,)``. Internal class ids.
        boxes: Shape ``(T, 5)``. Same format as the boxes of ``RTDETRTransformerv2OBB``.
    """

    labels: Tensor
    boxes: Tensor

    def __len__(self) -> int:
        return len(self.labels)


def get_oriented_targets(batch: OrientedObjectDetectionBatch) -> list[OrientedTargets]:
    """Returns the normalized targets per image."""
    height, width = batch["image"].shape[-2:]
    longer_side = max(height, width)
    size = [width, height, longer_side, longer_side, math.pi]
    return [
        OrientedTargets(labels=labels, boxes=boxes / boxes.new_tensor(size))
        for labels, boxes in zip(batch["classes"], batch["bboxes"])
    ]


def to_longer_side_units(boxes: Tensor, image_size: tuple[int, int]) -> Tensor:
    """Returns boxes with all lengths relative to the longer side and angles in radians.

    Args:
        boxes: Shape ``(*, 5)``. Same format as ``OrientedTargets.boxes``.
        image_size: ``(height, width)`` of the model input.
    """
    height, width = image_size
    longer_side = max(height, width)
    scale = [width / longer_side, height / longer_side, 1.0, 1.0, math.pi]
    return boxes.float() * boxes.new_tensor(scale).float()
