#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

import math

import cv2
import numpy as np
import pytest
import torch

from lightly_train._metrics.oriented_box_iou import (
    get_oriented_box_corners,
    oriented_box_iou,
)


def test_oriented_box_iou__opencv() -> None:
    generator = torch.Generator().manual_seed(0)
    scale = torch.tensor([60.0, 60.0, 80.0, 40.0, 2 * math.pi])
    offset = torch.tensor([0.0, 0.0, 2.0, 2.0, -math.pi])
    boxes1 = torch.rand(40, 5, generator=generator) * scale + offset
    boxes2 = torch.rand(50, 5, generator=generator) * scale + offset

    ious = oriented_box_iou(boxes1, boxes2)

    expected = [[_opencv_iou(box1, box2) for box2 in boxes2] for box1 in boxes1]
    assert (ious > 0).float().mean() > 0.3
    torch.testing.assert_close(
        ious, torch.tensor(expected, dtype=torch.float64), rtol=0, atol=1e-3
    )


@pytest.mark.parametrize(
    "box1, box2, expected",
    [
        pytest.param([0, 0, 4, 2, 0.3], [0, 0, 4, 2, 0.3], 1.0, id="identical"),
        pytest.param(
            [0, 0, 4, 2, 0.3], [0, 0, 2, 4, 0.3 + math.pi / 2], 1.0, id="swap"
        ),
        pytest.param([0, 0, 4, 2, 0], [0, 0, 4, 2, math.pi], 1.0, id="half_turn"),
        pytest.param([0, 0, 4, 2, 0], [0, 0, 2, 1, 0], 0.25, id="inside"),
        pytest.param([0, 0, 2, 2, 0], [1, 0, 2, 2, 0], 1 / 3, id="shared_edges"),
        pytest.param([0, 0, 2, 2, 0], [2, 0, 2, 2, 0], 0.0, id="touching"),
        pytest.param([0, 0, 2, 2, 0], [9, 0, 2, 2, 0], 0.0, id="apart"),
        pytest.param([0, 0, 4, 2, 0], [0, 0, 4, 2, math.pi / 2], 1 / 3, id="cross"),
        # The intersection is a regular octagon.
        pytest.param(
            [0, 0, 2, 2, 0], [0, 0, 2, 2, math.pi / 4], math.sqrt(0.5), id="octagon"
        ),
        pytest.param([0, 0, 0, 0, 0], [0, 0, 0, 0, 0], 0.0, id="no_area"),
    ],
)
@pytest.mark.parametrize("shift", [0.0, 20000.0])
def test_oriented_box_iou__known_values(
    box1: list[float], box2: list[float], expected: float, shift: float
) -> None:
    offset = torch.tensor([shift, shift, 0, 0, 0], dtype=torch.float64)
    boxes1 = torch.tensor([box1], dtype=torch.float64) + offset
    boxes2 = torch.tensor([box2], dtype=torch.float64) + offset

    assert oriented_box_iou(boxes1, boxes2).item() == pytest.approx(expected, abs=1e-6)
    assert oriented_box_iou(boxes2, boxes1).item() == pytest.approx(expected, abs=1e-6)


def test_oriented_box_iou__empty() -> None:
    assert oriented_box_iou(torch.zeros(0, 5), torch.ones(3, 5)).shape == (0, 3)
    assert oriented_box_iou(torch.ones(3, 5), torch.zeros(0, 5)).shape == (3, 0)


def _opencv_iou(box1: torch.Tensor, box2: torch.Tensor) -> float:
    rectangle1, rectangle2 = (
        ((cx, cy), (w, h), math.degrees(angle))
        for cx, cy, w, h, angle in [box1.tolist(), box2.tolist()]
    )
    _, points = cv2.rotatedRectangleIntersection(rectangle1, rectangle2)
    if points is None:
        return 0.0
    intersection = cv2.contourArea(cv2.convexHull(np.asarray(points)))
    area1, area2 = (w * h for _, (w, h), _ in [rectangle1, rectangle2])
    return float(intersection / (area1 + area2 - intersection))


def test_get_oriented_box_corners() -> None:
    boxes = torch.tensor(
        [[[10.0, 20.0, 4.0, 2.0, 0.0]], [[10.0, 20.0, 4.0, 2.0, math.pi / 2]]]
    )

    corners = get_oriented_box_corners(boxes)

    expected = [
        [[8, 19], [12, 19], [12, 21], [8, 21]],
        [[11, 18], [11, 22], [9, 22], [9, 18]],
    ]
    torch.testing.assert_close(corners, torch.tensor(expected).float()[:, None])
