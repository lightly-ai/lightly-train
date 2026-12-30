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
from torch.distributions import MultivariateNormal, kl_divergence

from lightly_train._task_models.oriented_object_detection_components.box_distances import (
    get_hausdorff_distance,
    get_kld_loss,
)


def _create_boxes(n: int) -> torch.Tensor:
    boxes = torch.rand(n, 5) * 0.5 + 0.1
    boxes[:, 4] *= math.pi
    return boxes


def _get_distribution(box: torch.Tensor) -> MultivariateNormal:
    x, y, w, h, angle = box.double()
    rotation = torch.stack(
        [
            torch.stack([angle.cos(), -angle.sin()]),
            torch.stack([angle.sin(), angle.cos()]),
        ]
    )
    covariance = rotation @ torch.diag(torch.stack([w, h]) ** 2 / 4) @ rotation.T
    return MultivariateNormal(torch.stack([x, y]), covariance)


def test_get_kld_loss__matches_torch() -> None:
    boxes, target_boxes = _create_boxes(5), _create_boxes(5)

    loss = get_kld_loss(boxes, target_boxes)

    for i in range(5):
        divergence = kl_divergence(
            _get_distribution(target_boxes[i]), _get_distribution(boxes[i])
        )
        expected = 1 - 1 / (1 + (1 + divergence).log())
        torch.testing.assert_close(loss[i], expected.float(), atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize(
    "box",
    [
        [0.5, 0.4, 0.3, 0.1, 0.2 + math.pi],
        [0.5, 0.4, 0.1, 0.3, 0.2 + math.pi / 2],
    ],
)
def test_get_kld_loss__same_rectangle(box: list[float]) -> None:
    target_box = torch.tensor([0.5, 0.4, 0.3, 0.1, 0.2])

    loss = get_kld_loss(torch.tensor(box), target_box)

    torch.testing.assert_close(loss, torch.tensor(0.0), atol=1e-4, rtol=0)


def test_get_kld_loss__empty_boxes_have_finite_gradients() -> None:
    boxes = torch.tensor([[0.5, 0.5, 0.0, 0.0, 0.0]], requires_grad=True)

    get_kld_loss(boxes, _create_boxes(1)).sum().backward()  # type: ignore[no-untyped-call]

    assert boxes.grad is not None
    assert boxes.grad.isfinite().all()


def test_get_hausdorff_distance() -> None:
    target_box = torch.tensor([0.5, 0.5, 0.4, 0.2, 0.0])
    boxes = torch.tensor(
        [
            # Same rectangle.
            [0.5, 0.5, 0.2, 0.4, math.pi / 2],
            # Moved.
            [0.53, 0.54, 0.4, 0.2, 0.0],
            # Wider by 0.1 on each side.
            [0.5, 0.5, 0.6, 0.2, 0.0],
        ]
    )

    distances = get_hausdorff_distance(boxes, target_box)

    torch.testing.assert_close(
        distances, torch.tensor([0.0, 0.05, 0.1]), atol=1e-6, rtol=0
    )


def test_get_hausdorff_distance__is_symmetric() -> None:
    boxes, target_boxes = _create_boxes(20), _create_boxes(20)

    torch.testing.assert_close(
        get_hausdorff_distance(boxes, target_boxes),
        get_hausdorff_distance(target_boxes, boxes),
    )
