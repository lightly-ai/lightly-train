#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
"""
EdgeCrafter: Compact ViTs for Edge Dense Prediction via Task-Specialized Distillation
Copyright (c) 2026 The EdgeCrafter Authors. All Rights Reserved.
---------------------------------------------------------------------------------
Modified from DETRPose (https://github.com/SebastianJanampa/DETRPose)
---------------------------------------------------------------------------------
Modified from Deformable DETR (https://github.com/fundamentalvision/Deformable-DETR)
Copyright (c) 2020 SenseTime. All Rights Reserved.
---------------------------------------------------------------------------------
Modified from DETR (https://github.com/facebookresearch/detr)
Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.
"""

# Modifications Copyright 2026 Lightly AG:
# - Ported from EdgeCrafter commit 87621f0 (Apache License 2.0).
# - Pass the OKS sigmas as an argument instead of hard-coding them per number of
#   keypoints.
# - Replace NaN costs.
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from scipy.optimize import linear_sum_assignment  # type: ignore[import-untyped]
from torch import Tensor, nn

from lightly_train._task_models.keypoint_detection_components.oks import compute_oks
from lightly_train._task_models.keypoint_detection_components.targets import (
    KeypointTargets,
    concatenate_targets,
)


class KeypointHungarianMatcher(nn.Module):
    """Assigns one prediction to every target based on class scores and keypoints."""

    sigmas: Tensor

    def __init__(
        self,
        *,
        sigmas: Sequence[float],
        cost_class: float,
        cost_keypoints: float,
        cost_oks: float,
        alpha: float,
        gamma: float,
    ) -> None:
        super().__init__()
        self.cost_class = cost_class
        self.cost_keypoints = cost_keypoints
        self.cost_oks = cost_oks
        self.alpha = alpha
        self.gamma = gamma
        self.register_buffer("sigmas", torch.tensor(sigmas), persistent=False)

    @torch.no_grad()
    def forward(
        self, outputs: dict[str, Any], targets: Sequence[KeypointTargets]
    ) -> list[tuple[Tensor, Tensor]]:
        """Match the predictions with the targets.

        Args:
            outputs:
                Dictionary with ``"pred_logits"`` of shape
                ``(B, num_queries, num_classes)`` and ``"pred_keypoints"`` of shape
                ``(B, num_queries, num_keypoints, 2)``.
            targets: One element per image.

        Returns:
            Query and target indices per image.
        """
        target = concatenate_targets(targets)
        costs = (
            self.cost_class * self._get_class_cost(outputs["pred_logits"], target)
            + self._get_keypoint_cost(outputs["pred_keypoints"], target)
        ).cpu()
        # Costs can be NaN in mixed precision training.
        costs = torch.nan_to_num(costs, nan=1.0)

        indices = []
        # Every image has its own targets.
        for image_index, image_costs in enumerate(
            torch.split(costs, [len(target) for target in targets], dim=-1)
        ):
            query_index, target_index = linear_sum_assignment(image_costs[image_index])
            indices.append(
                (torch.as_tensor(query_index), torch.as_tensor(target_index))
            )
        return indices

    def _get_class_cost(self, logits: Tensor, target: KeypointTargets) -> Tensor:
        """Focal cost of shape ``(B, num_queries, T)``."""
        scores = logits.sigmoid()[..., target.labels]
        positive = self.alpha * (1 - scores) ** self.gamma * -(scores + 1e-8).log()
        negative = (1 - self.alpha) * scores**self.gamma * -(1 - scores + 1e-8).log()
        cost: Tensor = positive - negative
        return cost

    def _get_keypoint_cost(self, keypoints: Tensor, target: KeypointTargets) -> Tensor:
        """L1 and OKS cost of shape ``(B, num_queries, T)``."""
        keypoints = keypoints[:, :, None]
        distances = (keypoints - target.keypoints).abs().sum(dim=-1)
        oks = compute_oks(
            keypoints=keypoints,
            target_keypoints=target.keypoints,
            is_labeled=target.is_labeled,
            areas=target.areas,
            sigmas=self.sigmas,
        )
        cost: Tensor = self.cost_keypoints * (distances * target.is_labeled).sum(dim=-1)
        cost = cost + self.cost_oks * (1 - oks)
        return cost
