#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from scipy.optimize import linear_sum_assignment  # type: ignore[import-untyped]
from torch import Tensor, nn

from lightly_train._task_models.oriented_object_detection_components.box_distances import (
    get_hausdorff_distance,
    get_kld_loss,
)
from lightly_train._task_models.oriented_object_detection_components.targets import (
    OrientedTargets,
    to_longer_side_units,
)


class OrientedHungarianMatcher(nn.Module):
    """Assigns one prediction to every target based on class scores and boxes."""

    def __init__(
        self,
        *,
        cost_class: float,
        cost_hausdorff: float,
        cost_kld: float,
        alpha: float,
        gamma: float,
    ) -> None:
        super().__init__()
        self.cost_class = cost_class
        self.cost_hausdorff = cost_hausdorff
        self.cost_kld = cost_kld
        self.alpha = alpha
        self.gamma = gamma

    @torch.no_grad()
    def forward(
        self,
        outputs: dict[str, Any],
        targets: Sequence[OrientedTargets],
        image_size: tuple[int, int],
    ) -> list[tuple[Tensor, Tensor]]:
        """Match the predictions with the targets.

        Args:
            outputs:
                Dictionary with ``"pred_logits"`` of shape
                ``(B, num_queries, num_classes)`` and ``"pred_boxes"`` of shape
                ``(B, num_queries, 5)``.
            targets: One element per image.
            image_size: ``(height, width)`` of the model input.

        Returns:
            Query and target indices per image.
        """
        # Predictions are only compared with the targets of the same image.
        costs = [
            self._get_cost(
                logits=logits.float(),
                boxes=to_longer_side_units(boxes, image_size),
                labels=target.labels,
                target_boxes=to_longer_side_units(target.boxes, image_size),
            )
            for logits, boxes, target in zip(
                outputs["pred_logits"], outputs["pred_boxes"], targets
            )
        ]
        # Costs can be NaN in mixed precision training. Move all costs at once to
        # synchronize with the GPU only once.
        all_costs = torch.cat(costs, dim=1).nan_to_num(nan=1.0).cpu()
        indices = []
        for cost in torch.split(all_costs, [len(target) for target in targets], dim=1):
            query_index, target_index = linear_sum_assignment(cost)
            indices.append(
                (torch.as_tensor(query_index), torch.as_tensor(target_index))
            )
        return indices

    def _get_cost(
        self, logits: Tensor, boxes: Tensor, labels: Tensor, target_boxes: Tensor
    ) -> Tensor:
        """Cost of shape ``(num_queries, T)``."""
        scores = logits.sigmoid()[:, labels]
        positive = self.alpha * (1 - scores) ** self.gamma * -(scores + 1e-8).log()
        negative = (1 - self.alpha) * scores**self.gamma * -(1 - scores + 1e-8).log()
        cost: Tensor = self.cost_class * (positive - negative)
        boxes = boxes[:, None]
        cost = cost + self.cost_kld * get_kld_loss(boxes, target_boxes)
        cost = cost + self.cost_hausdorff * get_hausdorff_distance(boxes, target_boxes)
        return cost
