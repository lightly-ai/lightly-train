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
# limitations under the License.#
"""
RT-DETRv4: Painlessly Furthering Real-Time Object Detection with Vision Foundation Models
Copyright (c) 2025 The RT-DETRv4 Authors. All Rights Reserved.
Modifications Copyright (c) 2026 The RiO-DETR Authors. All Rights Reserved.
"""

# Modifications Copyright 2026 Lightly AG:
# - Ported from RiO-DETR commit 125c132 (Apache License 2.0).
# - Removed the unused losses and box weights.
# - Support outputs without auxiliary predictions and non-square images.
# - Share the loss computation between all prediction heads.
from __future__ import annotations

from typing import Any, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torchvision.ops import sigmoid_focal_loss

from lightly_train._task_models.ltdetr_components.criterion_helpers import (
    Indices,
    get_loss_type,
    get_mean_across_devices,
    get_union_indices,
)
from lightly_train._task_models.ltdetr_components.denoising import DenoisingQueries
from lightly_train._task_models.oriented_object_detection_components.box_distances import (
    get_kld_loss,
)
from lightly_train._task_models.oriented_object_detection_components.matcher import (
    OrientedHungarianMatcher,
)
from lightly_train._task_models.oriented_object_detection_components.targets import (
    OrientedTargets,
    to_longer_side_units,
)


class OrientedObjectDetectionCriterion(nn.Module):
    """Focal loss for the class scores, L1 and KLD loss for the boxes."""

    def __init__(
        self,
        *,
        matcher: OrientedHungarianMatcher,
        weight_dict: dict[str, float],
        alpha: float,
        gamma: float,
    ) -> None:
        super().__init__()
        self.matcher = matcher
        self.weight_dict = weight_dict
        self.alpha = alpha
        self.gamma = gamma

    def forward(
        self,
        outputs: dict[str, Any],
        targets: Sequence[OrientedTargets],
        *,
        denoising: DenoisingQueries | None,
        image_size: tuple[int, int],
        world_size: int,
    ) -> dict[str, Tensor]:
        """Compute the weighted losses of all prediction heads.

        Args:
            outputs: Output of ``RTDETRTransformerv2OBB``.
            targets: One element per image.
            denoising: Denoising queries passed to the decoder.
            image_size: ``(height, width)`` of the model input.
            world_size: Number of processes.

        Returns:
            ``"loss_focal"``, ``"loss_l1"``, and ``"loss_kld"`` for the last layer. The
            losses of the other heads have an additional suffix.
        """
        heads = {"": outputs}
        for name, key in [("aux", "aux_outputs"), ("enc", "enc_aux_outputs")]:
            for i, head in enumerate(outputs.get(key, [])):
                heads[f"_{name}_{i}"] = head

        indices = {
            suffix: self.matcher(head, targets, image_size=image_size)
            for suffix, head in heads.items()
        }
        # All heads learn the boxes of all matches.
        box_indices = get_union_indices(list(indices.values()))
        device = outputs["pred_logits"].device
        num_matches = get_mean_across_devices(
            sum(len(query_index) for query_index, _ in box_indices),
            world_size=world_size,
            device=device,
        )
        num_targets = get_mean_across_devices(
            sum(len(target) for target in targets),
            world_size=world_size,
            device=device,
        )

        losses = {}
        for suffix, head in heads.items():
            losses[f"loss_focal{suffix}"] = self._get_class_loss(
                head, targets, indices=indices[suffix], normalizer=num_targets
            )
            l1_loss, kld_loss = _get_box_losses(
                head,
                targets,
                indices=box_indices,
                normalizer=num_matches,
                image_size=image_size,
            )
            losses[f"loss_l1{suffix}"] = l1_loss
            losses[f"loss_kld{suffix}"] = kld_loss

        if denoising is not None:
            num_groups = denoising.meta["dn_num_group"]
            dn_indices = [
                (
                    query_index,
                    torch.arange(len(target), device=device).repeat(num_groups),
                )
                for query_index, target in zip(
                    denoising.meta["dn_positive_idx"], targets
                )
            ]
            # There are no groups if none of the images has targets.
            normalizer = num_targets * max(1, num_groups)
            for i, head in enumerate(outputs["dn_aux_outputs"]):
                losses[f"loss_focal_dn_{i}"] = self._get_class_loss(
                    head, targets, indices=dn_indices, normalizer=normalizer
                )
                l1_loss, kld_loss = _get_box_losses(
                    head,
                    targets,
                    indices=dn_indices,
                    normalizer=normalizer,
                    image_size=image_size,
                )
                losses[f"loss_l1_dn_{i}"] = l1_loss
                losses[f"loss_kld_dn_{i}"] = kld_loss

        return {
            name: loss * self.weight_dict[get_loss_type(name)]
            for name, loss in losses.items()
        }

    def _get_class_loss(
        self,
        outputs: dict[str, Any],
        targets: Sequence[OrientedTargets],
        indices: Indices,
        normalizer: float,
    ) -> Tensor:
        logits = outputs["pred_logits"].float()
        image_index, query_index = _get_query_index(indices, device=logits.device)
        labels = torch.cat(
            [
                target.labels[target_index.to(logits.device)]
                for target, (_, target_index) in zip(targets, indices)
            ]
        )
        is_target = torch.zeros_like(logits)
        is_target[image_index, query_index, labels] = 1.0
        loss: Tensor = sigmoid_focal_loss(
            logits, is_target, alpha=self.alpha, gamma=self.gamma, reduction="sum"
        )
        return loss / normalizer


def _get_box_losses(
    outputs: dict[str, Any],
    targets: Sequence[OrientedTargets],
    indices: Indices,
    normalizer: float,
    image_size: tuple[int, int],
) -> tuple[Tensor, Tensor]:
    """Returns the L1 and KLD loss."""
    all_boxes = outputs["pred_boxes"].float()
    boxes = all_boxes[_get_query_index(indices, device=all_boxes.device)]
    target_boxes = torch.cat(
        [
            target.boxes[target_index.to(boxes.device)]
            for target, (_, target_index) in zip(targets, indices)
        ]
    )
    l1_loss = F.l1_loss(boxes, target_boxes, reduction="sum")
    kld_loss = get_kld_loss(
        to_longer_side_units(boxes, image_size),
        to_longer_side_units(target_boxes, image_size),
    ).sum()
    return l1_loss / normalizer, kld_loss / normalizer


def _get_query_index(indices: Indices, device: torch.device) -> tuple[Tensor, Tensor]:
    """Returns the image and query indices of all matches."""
    image_index = torch.cat(
        [torch.full_like(index, i) for i, (index, _) in enumerate(indices)]
    )
    query_index = torch.cat([index for index, _ in indices])
    return image_index.to(device), query_index.to(device)
