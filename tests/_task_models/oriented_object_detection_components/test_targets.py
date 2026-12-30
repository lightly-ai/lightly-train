#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

import math

import torch

from lightly_train._task_models.oriented_object_detection_components.targets import (
    get_oriented_targets,
    to_longer_side_units,
)


def test_get_oriented_targets() -> None:
    boxes = torch.tensor([[50.0, 25.0, 100.0, 20.0, math.pi / 2]])
    batch = {
        "image_path": ["a.jpg", "b.jpg"],
        "image": torch.zeros(2, 3, 100, 200),
        "bboxes": [boxes, torch.zeros(0, 5)],
        "classes": [torch.tensor([3]), torch.zeros(0, dtype=torch.long)],
        "original_size": [(200, 100), (200, 100)],
    }

    targets = get_oriented_targets(batch)  # type: ignore[arg-type]

    assert [len(target) for target in targets] == [1, 0]
    assert targets[0].labels.tolist() == [3]
    torch.testing.assert_close(
        targets[0].boxes, torch.tensor([[0.25, 0.25, 0.5, 0.1, 0.5]])
    )
    # Same box in units of the longer side.
    torch.testing.assert_close(
        to_longer_side_units(targets[0].boxes, image_size=(100, 200)),
        boxes / torch.tensor([200, 200, 200, 200, 1]),
    )
