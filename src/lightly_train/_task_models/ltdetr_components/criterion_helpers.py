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
"""

# Modifications Copyright 2026 Lightly AG:
# - Ported from EdgeCrafter commit 87621f0 (Apache License 2.0).
# - Extracted from the keypoint detection criterion.
from __future__ import annotations

from typing import Sequence, Tuple

import torch
from torch import Tensor

from lightly_train._task_models.ltdetr_components.dist_utils import (
    is_dist_available_and_initialized,
)

# Query and target indices per image.
Indices = Sequence[Tuple[Tensor, Tensor]]


def get_union_indices(
    indices_per_head: Sequence[Indices],
) -> list[tuple[Tensor, Tensor]]:
    """Returns the matches of all heads for every image.

    A query that is matched with multiple targets keeps the most common one.
    """
    results = []
    for image_indices in zip(*indices_per_head):
        queries = torch.cat([query_index for query_index, _ in image_indices])
        targets = torch.cat([target_index for _, target_index in image_indices])
        # Encode pairs as integers because torch.unique is much slower for rows.
        num_targets = int(targets.max()) + 1 if len(targets) > 0 else 1
        unique_pairs, counts = torch.unique(
            queries * num_targets + targets, return_counts=True
        )
        order = counts.argsort(descending=True, stable=True)
        query_to_target: dict[int, int] = {}
        for pair in unique_pairs[order].tolist():
            query_index, target_index = divmod(pair, num_targets)
            query_to_target.setdefault(query_index, target_index)
        results.append(
            (
                torch.tensor(list(query_to_target.keys()), dtype=torch.long),
                torch.tensor(list(query_to_target.values()), dtype=torch.long),
            )
        )
    return results


def get_mean_across_devices(value: int, world_size: int, device: torch.device) -> float:
    """Returns the mean over all processes, but at least 1."""
    mean = torch.tensor([value], dtype=torch.float, device=device)
    if is_dist_available_and_initialized():  # type: ignore[no-untyped-call]
        torch.distributed.all_reduce(mean)
    return max(1.0, mean.item() / world_size)


def get_loss_type(name: str) -> str:
    """Removes the suffix, e.g. ``"loss_vfl_dn_0"`` becomes ``"loss_vfl"``."""
    return "_".join(name.split("_")[:2])
