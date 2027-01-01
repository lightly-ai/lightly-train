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
Modified from DINO (https://github.com/IDEA-Research/DINO)
Copyright (c) 2022 IDEA. All Rights Reserved.
---------------------------------------------------------------------------------
Modified from DN-DETR (https://github.com/IDEA-Research/DN-DETR)
Copyright (c) 2022 IDEA. All Rights Reserved.
"""

# Modifications Copyright 2026 Lightly AG:
# - Ported from EdgeCrafter commit 87621f0 (Apache License 2.0).
# - Return ``KeypointDenoisingQueries`` instead of a tuple. The embeddings are applied in
#   the decoder, so that creating the queries does not need any model weights.
# - Create all queries with batched tensor operations.
# - Return empty queries if there are no targets.
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

from lightly_train._task_models.keypoint_detection_components.targets import (
    KeypointTargets,
)


@dataclass
class KeypointDenoisingQueries:
    """Noised ground truth passed to the decoder as extra queries during training.

    - Queries are ordered as ``num_groups`` groups with ``max_num_targets`` positive
      queries followed by ``max_num_targets`` negative queries.
    - ``N = 2 * num_groups * max_num_targets``

    Attributes:
        labels: Shape ``(B, N)``. Noised class ids.
        reference_points:
            Shape ``(B, N, 1 + num_keypoints, 2)``. Normalized center and noised
            keypoints.
        is_valid: Shape ``(B, N)``. False for padding.
        attn_mask:
            Shape ``(N + num_queries, N + num_queries)``. True where attention is
            blocked.
        num_groups: Number of groups.
        max_num_targets: Largest number of targets in an image.
    """

    labels: Tensor
    reference_points: Tensor
    is_valid: Tensor
    attn_mask: Tensor
    num_groups: int
    max_num_targets: int

    def get_positive_indices(self, num_targets: int) -> tuple[Tensor, Tensor]:
        """Returns the positive queries and their targets for an image."""
        target_index = torch.arange(num_targets)
        offsets = 2 * self.max_num_targets * torch.arange(self.num_groups)
        query_index = (offsets[:, None] + target_index).flatten()
        return query_index, target_index.repeat(self.num_groups)


def get_keypoint_denoising_queries(
    *,
    targets: Sequence[KeypointTargets],
    sigmas: Tensor,
    num_queries: int,
    num_classes: int,
    image_size: tuple[int, int],
    num_denoising: int = 20,
    label_noise_ratio: float = 0.5,
) -> KeypointDenoisingQueries:
    """Create contrastive denoising queries from the ground truth.

    Args:
        targets: One element per image.
        sigmas: Shape ``(num_keypoints,)``. OKS tolerance per keypoint.
        num_queries: Number of decoder queries without the denoising queries.
        num_classes: Noised labels are sampled from ``[0, num_classes)``.
        image_size: ``(height, width)`` of the images.
        num_denoising: Approximate number of positive queries per image.
        label_noise_ratio: Labels are noised with half of this probability.
    """
    device = sigmas.device
    max_num_targets = max(len(target) for target in targets)
    num_groups = max(1, num_denoising // max(1, max_num_targets))

    # Pad to (B, max_num_targets, ...).
    num_targets = torch.tensor([len(target) for target in targets], device=device)
    is_valid = torch.arange(max_num_targets, device=device) < num_targets[:, None]
    labels = _pad([target.labels for target in targets])
    boxes = _pad([target.boxes for target in targets])
    keypoints = _pad([target.keypoints for target in targets])
    is_labeled = _pad([target.is_labeled for target in targets])
    areas = _pad([target.areas for target in targets])

    # Repeat to (B, num_groups, 2, max_num_targets, ...).
    is_valid, labels, boxes, keypoints, is_labeled, areas = (
        x[:, None, None].expand(-1, num_groups, 2, *x.shape[1:])
        for x in (is_valid, labels, boxes, keypoints, is_labeled, areas)
    )

    is_noised = torch.rand(labels.shape, device=device) < 0.5 * label_noise_ratio
    labels = torch.where(is_noised, torch.randint_like(labels, num_classes), labels)

    keypoints = keypoints + is_labeled[..., None] * _get_keypoint_noise(
        areas=areas, sigmas=sigmas, image_size=image_size
    )
    # ECPose averages the two halves of the cxcywh boxes. This is not the box center.
    centers = (boxes[..., :2] + boxes[..., 2:]) / 2
    reference_points = torch.cat([centers[..., None, :], keypoints], dim=-2)
    reference_points = torch.where(
        is_valid[..., None, None], reference_points, reference_points.new_tensor(0.5)
    )

    return KeypointDenoisingQueries(
        labels=labels.flatten(1, 3),
        reference_points=reference_points.clamp(min=1e-3, max=1 - 1e-3).flatten(1, 3),
        is_valid=is_valid.flatten(1, 3),
        attn_mask=_get_attn_mask(
            num_groups=num_groups,
            group_size=2 * max_num_targets,
            num_queries=num_queries,
            device=device,
        ),
        num_groups=num_groups,
        max_num_targets=max_num_targets,
    )


def _get_keypoint_noise(
    *, areas: Tensor, sigmas: Tensor, image_size: tuple[int, int]
) -> Tensor:
    """Returns offsets of shape ``(B, num_groups, 2, T, num_keypoints, 2)``.

    Args:
        areas: Shape ``(B, num_groups, 2, T)``.
        sigmas: Shape ``(num_keypoints,)``.
        image_size: ``(height, width)`` of the images.
    """
    height, width = image_size
    shape = (*areas.shape, len(sigmas))

    # Negative log of the keypoint similarity: at least 0.5 for positives and between
    # 0.1 and 0.5 for negatives.
    positive, negative = -math.log(0.5), -math.log(0.1)
    minimum = areas.new_tensor([0.0, positive])[:, None, None]
    maximum = areas.new_tensor([positive, negative])[:, None, None]
    exponents = minimum + (maximum - minimum) * torch.rand(shape, device=areas.device)
    variances = (2 * sigmas).square()
    distances = (2 * exponents * variances * areas[..., None] * height * width).sqrt()
    distances = distances / max(height, width)

    # ECPose normalizes over the keypoints with p=-1 instead of over the coordinates
    # with p=2. Offsets are thereby positive and most of them leave the image. The
    # published results were trained like this.
    # The center is part of the normalization.
    directions = torch.rand((*areas.shape, 1 + len(sigmas), 2), device=areas.device)
    directions = F.normalize(directions, p=-1, dim=-2)[..., 1:, :]
    return distances[..., None] * directions


def _get_attn_mask(
    *, num_groups: int, group_size: int, num_queries: int, device: torch.device
) -> Tensor:
    """Returns a mask that is True where attention is blocked.

    - Matching queries cannot see denoising queries.
    - Denoising queries can see their own group and the matching queries.
    """
    group = torch.arange(num_groups, device=device).repeat_interleave(group_size)
    group = torch.cat([group, group.new_full((num_queries,), num_groups)])
    return (group[:, None] != group) & (group < num_groups)


def _pad(tensors: Sequence[Tensor]) -> Tensor:
    return torch.nn.utils.rnn.pad_sequence(list(tensors), batch_first=True)
