#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

import logging

import pytest
import torch
from _pytest.logging import LogCaptureFixture
from _pytest.monkeypatch import MonkeyPatch
from torch import Tensor
from torchvision import ops as torchvision_ops

from lightly_train._task_models import box_ops
from lightly_train._task_models.box_ops import (
    box_iou,
    box_iou_aligned,
    generalized_box_iou,
    generalized_box_iou_aligned,
    sanitize_boxes_cxcywh_normalized,
)


def test_sanitize_boxes_cxcywh_normalized_clamps_without_warning(
    caplog: LogCaptureFixture,
    monkeypatch: MonkeyPatch,
) -> None:
    monkeypatch.setattr(box_ops, "_invalid_bbox_warning_emitted", False)
    boxes = torch.tensor(
        [[-0.5, 0.25, 1.5, 0.75], [0.2, 1.2, 0.0, -0.1]],
        dtype=torch.float32,
    )

    with caplog.at_level(logging.WARNING, logger=box_ops.__name__):
        sanitized = sanitize_boxes_cxcywh_normalized(boxes)

    expected = torch.tensor(
        [[0.0, 0.25, 1.0, 0.75], [0.2, 1.0, 0.0, 0.0]],
        dtype=torch.float32,
    )
    torch.testing.assert_close(sanitized, expected)
    assert caplog.records == []


def test_sanitize_boxes_cxcywh_normalized_replaces_invalid_values(
    caplog: LogCaptureFixture,
    monkeypatch: MonkeyPatch,
) -> None:
    monkeypatch.setattr(box_ops, "_invalid_bbox_warning_emitted", False)
    boxes = torch.tensor(
        [[torch.nan, torch.inf, -torch.inf, 0.5]],
        dtype=torch.float32,
    )

    with caplog.at_level(logging.WARNING, logger=box_ops.__name__):
        sanitized = sanitize_boxes_cxcywh_normalized(boxes)

    expected = torch.tensor([[0.0, 1.0, 0.0, 0.5]], dtype=torch.float32)
    torch.testing.assert_close(sanitized, expected)
    assert len(caplog.records) == 1
    assert "Found invalid predicted bbox values" in caplog.records[0].message


def test_sanitize_boxes_cxcywh_normalized_warns_only_once(
    caplog: LogCaptureFixture,
    monkeypatch: MonkeyPatch,
) -> None:
    monkeypatch.setattr(box_ops, "_invalid_bbox_warning_emitted", False)
    boxes = torch.tensor([[torch.nan, 0.2, 0.3, 0.4]], dtype=torch.float32)

    with caplog.at_level(logging.WARNING, logger=box_ops.__name__):
        sanitize_boxes_cxcywh_normalized(boxes)
        sanitize_boxes_cxcywh_normalized(boxes)

    assert len(caplog.records) == 1


@pytest.mark.parametrize("eps", [None, 1e-6])
def test_box_iou(eps: float | None) -> None:
    boxes1, boxes2 = _random_boxes(5, seed=0), _random_boxes(3, seed=1)

    iou = box_iou(boxes1, boxes2, eps=eps)

    torch.testing.assert_close(iou, torchvision_ops.box_iou(boxes1, boxes2))


def test_box_iou__batched() -> None:
    boxes1 = torch.stack([_random_boxes(5, seed=0), _random_boxes(5, seed=1)])
    boxes2 = torch.stack([_random_boxes(3, seed=2), _random_boxes(3, seed=3)])

    iou = box_iou(boxes1, boxes2)

    expected = torch.stack([box_iou(b1, b2) for b1, b2 in zip(boxes1, boxes2)])
    assert torch.equal(iou, expected)


@pytest.mark.parametrize("num_boxes", [0, 1, 5])
@pytest.mark.parametrize("eps", [None, 1e-6])
def test_box_iou_aligned__matches_pairwise_diagonal(
    num_boxes: int, eps: float | None
) -> None:
    boxes1, boxes2 = _random_boxes(num_boxes, seed=0), _random_boxes(num_boxes, seed=1)

    iou = box_iou_aligned(boxes1, boxes2, eps=eps)

    assert iou.shape == (num_boxes,)
    assert torch.equal(iou, torch.diag(box_iou(boxes1, boxes2, eps=eps)))


def test_box_iou_aligned__eps() -> None:
    # The union is 1e-8.
    boxes = torch.tensor([[0.0, 0.0, 1e-4, 1e-4]])

    torch.testing.assert_close(box_iou_aligned(boxes, boxes), torch.tensor([1.0]))
    torch.testing.assert_close(
        box_iou_aligned(boxes, boxes, eps=1e-6), torch.tensor([0.01])
    )


def test_box_iou_aligned__degenerate_boxes() -> None:
    boxes = torch.tensor([[0.5, 0.5, 0.5, 0.5]])

    assert box_iou_aligned(boxes, boxes).isnan().all()
    assert torch.equal(box_iou_aligned(boxes, boxes, eps=1e-6), torch.zeros(1))


@pytest.mark.parametrize("eps", [None, 1e-6])
def test_generalized_box_iou(eps: float | None) -> None:
    boxes1, boxes2 = _random_boxes(5, seed=0), _random_boxes(3, seed=1)

    giou = generalized_box_iou(boxes1, boxes2, eps=eps)

    torch.testing.assert_close(
        giou, torchvision_ops.generalized_box_iou(boxes1, boxes2)
    )


@pytest.mark.parametrize("num_boxes", [0, 1, 5])
@pytest.mark.parametrize("eps", [None, 1e-6])
def test_generalized_box_iou_aligned__matches_pairwise_diagonal(
    num_boxes: int, eps: float | None
) -> None:
    boxes1, boxes2 = _random_boxes(num_boxes, seed=0), _random_boxes(num_boxes, seed=1)
    boxes1_pairwise = boxes1.clone().requires_grad_()
    boxes1.requires_grad_()

    giou = generalized_box_iou_aligned(boxes1, boxes2, eps=eps)
    giou_pairwise = torch.diag(generalized_box_iou(boxes1_pairwise, boxes2, eps=eps))
    giou.sum().backward()  # type: ignore[no-untyped-call]
    giou_pairwise.sum().backward()  # type: ignore[no-untyped-call]

    assert giou.shape == (num_boxes,)
    assert torch.equal(giou, giou_pairwise)
    assert boxes1.grad is not None and boxes1_pairwise.grad is not None
    assert torch.equal(boxes1.grad, boxes1_pairwise.grad)


def test_generalized_box_iou_aligned__eps() -> None:
    # The union and the enclosing area are 1e-8.
    boxes = torch.tensor([[0.0, 0.0, 1e-4, 1e-4]])

    torch.testing.assert_close(
        generalized_box_iou_aligned(boxes, boxes), torch.tensor([1.0])
    )
    torch.testing.assert_close(
        generalized_box_iou_aligned(boxes, boxes, eps=1e-6), torch.tensor([0.01])
    )


def test_generalized_box_iou_aligned__degenerate_boxes() -> None:
    boxes = torch.tensor([[0.5, 0.5, 0.5, 0.5]])

    assert generalized_box_iou_aligned(boxes, boxes).isnan().all()
    assert torch.equal(
        generalized_box_iou_aligned(boxes, boxes, eps=1e-6), torch.zeros(1)
    )


def _random_boxes(num_boxes: int, seed: int) -> Tensor:
    generator = torch.Generator().manual_seed(seed)
    top_left = torch.rand(num_boxes, 2, generator=generator) * 0.5
    size = 0.1 + torch.rand(num_boxes, 2, generator=generator) * 0.4
    return torch.cat([top_left, top_left + size], dim=1)
