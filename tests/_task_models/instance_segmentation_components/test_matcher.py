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

from lightly_train._task_models.instance_segmentation_components.matcher import (
    MaskAwareHungarianMatcher,
)


class TestMaskAwareHungarianMatcher:
    @pytest.mark.parametrize(
        "num_targets",
        [[0, 0], [1, 1], [0, 1, 4], [12, 3, 0]],
        ids=["empty", "one", "uneven", "more_targets_than_queries"],
    )
    @pytest.mark.parametrize("pred_masks", [True, False])
    @pytest.mark.parametrize("nan_predictions", [True, False])
    def test_forward__matches_single_images(
        self, num_targets: list[int], pred_masks: bool, nan_predictions: bool
    ) -> None:
        torch.manual_seed(0)
        batch_size = len(num_targets)
        outputs = {
            "pred_logits": torch.randn(batch_size, 10, 5),
            "pred_boxes": 0.1 + 0.8 * torch.rand(batch_size, 10, 4),
        }
        if pred_masks:
            outputs["pred_masks"] = torch.randn(batch_size, 10, 8, 8)
        if nan_predictions:
            for output in outputs.values():
                output[-1, :3] = torch.nan
        targets = [
            {
                "labels": torch.randint(0, 5, (n,)),
                "boxes": 0.1 + 0.8 * torch.rand(n, 4),
                "masks": torch.rand(n, 32, 32) > 0.5,
            }
            for n in num_targets
        ]
        matcher = _create_matcher()

        torch.manual_seed(1)
        indices = matcher(outputs, targets)["indices"]

        assert len(indices) == batch_size
        for i, (pred_indices, target_indices) in enumerate(indices):
            # Use the same random points as for the full batch.
            torch.manual_seed(1)
            [(expected_pred, expected_target)] = matcher(
                {k: v[i : i + 1] for k, v in outputs.items()}, [targets[i]]
            )["indices"]
            assert len(pred_indices) == min(10, num_targets[i])
            assert torch.equal(pred_indices, expected_pred)
            assert torch.equal(target_indices, expected_target)

    def test_forward__mask_costs(self) -> None:
        # The masks are the only difference between the predictions.
        target_masks = torch.zeros(2, 16, 16, dtype=torch.bool)
        target_masks[0, :8] = True
        target_masks[1, 8:] = True
        outputs = {
            "pred_logits": torch.zeros(2, 2, 5),
            "pred_boxes": torch.full((2, 2, 4), 0.5),
            "pred_masks": 20.0 * torch.stack([target_masks, target_masks.flip(0)]) - 10,
        }
        targets = [
            {
                "labels": torch.zeros(n, dtype=torch.int64),
                "boxes": torch.full((n, 4), 0.5),
                "masks": target_masks[:n],
            }
            for n in [1, 2]
        ]

        indices = _create_matcher()(outputs, targets)["indices"]

        assert [(i.tolist(), j.tolist()) for i, j in indices] == [
            ([0], [0]),
            ([0, 1], [1, 0]),
        ]

    def test_forward__draws_points_once_per_batch(self) -> None:
        outputs = {
            "pred_logits": torch.randn(2, 10, 5),
            "pred_boxes": torch.rand(2, 10, 4),
            "pred_masks": torch.randn(2, 10, 8, 8),
        }
        targets = [
            {
                "labels": torch.zeros(n, dtype=torch.int64),
                "boxes": torch.rand(n, 4),
                "masks": torch.ones(n, 32, 32, dtype=torch.bool),
            }
            for n in [1, 3]
        ]

        torch.manual_seed(0)
        _create_matcher()(outputs, targets)
        rng_state = torch.get_rng_state()

        torch.manual_seed(0)
        torch.rand(1, 64, 2)
        assert torch.equal(rng_state, torch.get_rng_state())


def _create_matcher() -> MaskAwareHungarianMatcher:
    return MaskAwareHungarianMatcher(
        weight_dict={
            "cost_class": 2.0,
            "cost_bbox": 5.0,
            "cost_giou": 2.0,
            "cost_mask": 5.0,
            "cost_dice": 5.0,
        },
        num_points=64,
    )
