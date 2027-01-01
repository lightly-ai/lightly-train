#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence

from lightly_train._task_models.ltdetr_components.denoising import DenoisingQueries
from lightly_train._task_models.ltdetr_components.utils import inverse_sigmoid
from lightly_train._task_models.oriented_object_detection_components.targets import (
    OrientedTargets,
)


def get_oriented_denoising_queries(
    targets: Sequence[OrientedTargets],
    *,
    num_classes: int,
    num_queries: int,
    num_denoising: int,
    label_noise_ratio: float,
    box_noise_scale: float,
    image_size: tuple[int, int],
) -> DenoisingQueries | None:
    """Create contrastive denoising queries for oriented boxes.

    Queries are ordered by group. Each group has one positive query per target followed
    by one negative query per target. Images with fewer targets are padded.

    Args:
        targets: One element per image.
        num_classes: Number of classes. Also the class id of the padding.
        num_queries: Number of matching queries.
        num_denoising: Approximate number of positive queries per image.
        label_noise_ratio: Half of this ratio of the labels is replaced.
        box_noise_scale: Scales the noise of the boxes.
        image_size: ``(height, width)`` of the model input.

    Returns:
        The denoising queries, or None if ``num_denoising`` is 0.
    """
    if num_denoising <= 0:
        return None

    max_targets = max(len(target) for target in targets)
    num_groups = max(1, num_denoising // max_targets) if max_targets > 0 else 0
    group_size = 2 * max_targets
    labels = pad_sequence(
        [target.labels for target in targets],
        batch_first=True,
        padding_value=num_classes,
    ).repeat(1, 2 * num_groups)
    boxes = pad_sequence([target.boxes for target in targets], batch_first=True).repeat(
        1, 2 * num_groups, 1
    )
    is_negative = (
        torch.arange(num_groups * group_size, device=boxes.device) % max(1, group_size)
        >= max_targets
    )

    return DenoisingQueries(
        labels=_add_label_noise(
            labels, num_classes=num_classes, label_noise_ratio=label_noise_ratio
        ),
        boxes_unact=inverse_sigmoid(
            _add_box_noise(
                boxes,
                is_negative=is_negative,
                box_noise_scale=box_noise_scale,
                image_size=image_size,
            )
        ),
        attn_mask=_get_attention_mask(
            num_groups=num_groups,
            group_size=group_size,
            num_queries=num_queries,
            device=boxes.device,
        ),
        meta={
            "dn_positive_idx": [
                (
                    torch.arange(num_groups, device=boxes.device)[:, None] * group_size
                    + torch.arange(len(target), device=boxes.device)
                ).flatten()
                for target in targets
            ],
            "dn_num_group": num_groups,
            "dn_num_split": [num_groups * group_size, num_queries],
        },
    )


def _add_label_noise(
    labels: Tensor, num_classes: int, label_noise_ratio: float
) -> Tensor:
    is_noised = torch.rand(labels.shape, device=labels.device) < label_noise_ratio / 2
    is_padding = labels == num_classes
    return torch.where(
        is_noised & ~is_padding, torch.randint_like(labels, num_classes), labels
    )


def _add_box_noise(
    boxes: Tensor,
    is_negative: Tensor,
    box_noise_scale: float,
    image_size: tuple[int, int],
) -> Tensor:
    """Moves and resizes the boxes by up to half of their size.

    Negatives change by half of their size up to their full size. Angles don't change.
    """
    height, width = image_size
    longer_side = max(height, width)
    sizes = boxes[..., 2:4]
    limits = torch.cat(
        [sizes * sizes.new_tensor([longer_side / width, longer_side / height]), sizes],
        dim=-1,
    )
    strength = torch.rand_like(limits) + is_negative[:, None]
    sign = torch.randint_like(limits, 2) * 2 - 1
    noise = sign * strength * limits / 2 * box_noise_scale
    return torch.cat([boxes[..., :4] + noise, boxes[..., 4:]], dim=-1).clamp(0, 1)


def _get_attention_mask(
    num_groups: int, group_size: int, num_queries: int, device: torch.device
) -> Tensor:
    """Returns a mask that is True where a query (row) must not see another (column).

    Denoising queries only see their own group and the matching queries. Matching
    queries don't see the denoising queries because they contain the targets.
    """
    groups = torch.arange(num_groups, device=device).repeat_interleave(group_size)
    groups = torch.cat([groups, groups.new_full((num_queries,), -1)])
    return (groups[:, None] != groups) & (groups >= 0)
