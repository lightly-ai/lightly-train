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

from lightly_train._task_models.oriented_object_detection_components.matcher import (
    OrientedHungarianMatcher,
)
from lightly_train._task_models.oriented_object_detection_components.targets import (
    OrientedTargets,
)


def _create_matcher(**kwargs: float) -> OrientedHungarianMatcher:
    costs = {"cost_class": 2.0, "cost_hausdorff": 5.0, "cost_kld": 5.0, **kwargs}
    return OrientedHungarianMatcher(alpha=0.25, gamma=2.0, **costs)


class TestOrientedHungarianMatcher:
    @pytest.mark.parametrize("cost", ["cost_hausdorff", "cost_kld"])
    def test_forward__boxes(self, cost: str) -> None:
        costs = {"cost_class": 0.0, "cost_hausdorff": 0.0, "cost_kld": 0.0, cost: 1.0}
        boxes = torch.rand(2, 10, 5) * 0.5 + 0.2
        order = torch.tensor([7, 2, 5])
        targets = [
            OrientedTargets(labels=torch.tensor([0, 1, 1]), boxes=boxes[0, order]),
            OrientedTargets(labels=torch.tensor([1]), boxes=boxes[1, 4:5]),
        ]

        indices = _create_matcher(**costs)(
            {"pred_logits": torch.zeros(2, 10, 2), "pred_boxes": boxes},
            targets,
            image_size=(64, 128),
        )

        pairs = [dict(zip(t.tolist(), q.tolist())) for q, t in indices]
        assert pairs == [{0: 7, 1: 2, 2: 5}, {0: 4}]

    def test_forward__classes(self) -> None:
        logits = torch.full((1, 3, 2), -4.0)
        logits[0, 2, 1] = 4.0
        box = torch.tensor([[0.5, 0.5, 0.2, 0.1, 0.3]])

        indices = _create_matcher()(
            {"pred_logits": logits, "pred_boxes": box.expand(1, 3, 5)},
            [OrientedTargets(labels=torch.tensor([1]), boxes=box)],
            image_size=(64, 64),
        )

        assert indices[0][0].tolist() == [2]

    def test_forward__nan_and_no_targets(self) -> None:
        targets = [
            OrientedTargets(labels=torch.tensor([1]), boxes=torch.rand(1, 5)),
            OrientedTargets(
                labels=torch.zeros(0, dtype=torch.long), boxes=torch.zeros(0, 5)
            ),
        ]

        indices = _create_matcher()(
            {
                "pred_logits": torch.full((2, 3, 2), torch.nan),
                "pred_boxes": torch.full((2, 3, 5), torch.nan),
            },
            targets,
            image_size=(64, 64),
        )

        assert [len(query_index) for query_index, _ in indices] == [1, 0]
