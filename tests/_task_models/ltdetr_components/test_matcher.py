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
from scipy.optimize import linear_sum_assignment  # type: ignore[import-untyped]
from torch import Tensor
from torchvision.ops import box_convert, generalized_box_iou

from lightly_train._task_models.ltdetr_components.matcher import HungarianMatcher


class TestHungarianMatcher:
    @pytest.mark.parametrize(
        "num_targets",
        [[0, 0], [1, 1], [0, 1, 4], [12, 3, 0]],
        ids=["empty", "one", "uneven", "more_targets_than_queries"],
    )
    @pytest.mark.parametrize("use_focal_loss", [True, False])
    @pytest.mark.parametrize("nan_predictions", [True, False])
    def test_forward__matches_per_image_reference(
        self, num_targets: list[int], use_focal_loss: bool, nan_predictions: bool
    ) -> None:
        torch.manual_seed(0)
        logits = torch.randn(len(num_targets), 10, 5)
        boxes = 0.1 + 0.8 * torch.rand(len(num_targets), 10, 4)
        if nan_predictions:
            logits[-1, :3] = torch.nan
            boxes[-1, 2:5] = torch.nan
        targets = [
            {
                "labels": torch.randint(0, 5, (n,)),
                "boxes": 0.1 + 0.8 * torch.rand(n, 4),
            }
            for n in num_targets
        ]
        matcher = HungarianMatcher(  # type: ignore[no-untyped-call]
            weight_dict={"cost_class": 2.0, "cost_bbox": 5.0, "cost_giou": 2.0},
            use_focal_loss=use_focal_loss,
        )

        indices = matcher({"pred_logits": logits, "pred_boxes": boxes}, targets)[
            "indices"
        ]

        assert len(indices) == len(num_targets)
        for i, (pred_indices, target_indices) in enumerate(indices):
            cost = _reference_cost(
                logits=logits[i],
                boxes=boxes[i],
                labels=targets[i]["labels"],
                target_boxes=targets[i]["boxes"],
                use_focal_loss=use_focal_loss,
            )
            expected_pred, expected_target = linear_sum_assignment(cost)
            assert pred_indices.tolist() == expected_pred.tolist()
            assert target_indices.tolist() == expected_target.tolist()


def _reference_cost(
    logits: Tensor,
    boxes: Tensor,
    labels: Tensor,
    target_boxes: Tensor,
    use_focal_loss: bool,
) -> Tensor:
    if use_focal_loss:
        prob = logits.sigmoid()[:, labels]
        positive = 0.25 * (1 - prob) ** 2 * -(prob + 1e-8).log()
        negative = 0.75 * prob**2 * -(1 - prob + 1e-8).log()
        cost_class = positive - negative
    else:
        cost_class = -logits.softmax(-1)[:, labels]
    boxes = boxes.nan_to_num(0.0)
    cost_bbox = (boxes[:, None] - target_boxes[None]).abs().sum(-1)
    cost_giou = -generalized_box_iou(
        box_convert(boxes, "cxcywh", "xyxy"),
        box_convert(target_boxes, "cxcywh", "xyxy"),
    )
    cost: Tensor = 5.0 * cost_bbox + 2.0 * cost_class + 2.0 * cost_giou
    return cost.nan_to_num(1.0)
