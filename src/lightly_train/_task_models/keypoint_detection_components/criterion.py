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
# - Removed the unused focal, MAL, and distillation losses.
# - Support outputs without auxiliary predictions.
# - Share the loss computation between all prediction heads.
from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from lightly_train._task_models.keypoint_detection_components.denoising import (
    KeypointDenoisingQueries,
)
from lightly_train._task_models.keypoint_detection_components.matcher import (
    KeypointHungarianMatcher,
)
from lightly_train._task_models.keypoint_detection_components.oks import compute_oks
from lightly_train._task_models.keypoint_detection_components.targets import (
    KeypointTargets,
    concatenate_targets,
)
from lightly_train._task_models.ltdetr_components.dist_utils import (
    is_dist_available_and_initialized,
)

# Query and target indices per image.
_Indices = Sequence[Tuple[Tensor, Tensor]]


class KeypointDetectionCriterion(nn.Module):
    """Varifocal loss for the class scores, L1 and OKS loss for the keypoints."""

    sigmas: Tensor

    def __init__(
        self,
        *,
        matcher: KeypointHungarianMatcher,
        sigmas: Sequence[float],
        weight_dict: dict[str, float],
        alpha: float,
        gamma: float,
    ) -> None:
        super().__init__()
        self.matcher = matcher
        self.weight_dict = weight_dict
        self.alpha = alpha
        self.gamma = gamma
        self.register_buffer("sigmas", torch.tensor(sigmas), persistent=False)

    def forward(
        self,
        outputs: dict[str, Any],
        targets: Sequence[KeypointTargets],
        denoising: KeypointDenoisingQueries | None,
        world_size: int,
    ) -> dict[str, Tensor]:
        """Compute the weighted losses of all prediction heads.

        Args:
            outputs: Output of ``PoseTransformer``.
            targets: One element per image.
            denoising: Denoising queries passed to the decoder.
            world_size: Number of processes.

        Returns:
            ``"loss_vfl"``, ``"loss_keypoints"``, and ``"loss_oks"`` for the last layer.
            The losses of the other heads have an additional suffix.
        """
        heads = {"": outputs}
        if "aux_outputs" in outputs:
            for i, aux_outputs in enumerate(outputs["aux_outputs"]):
                heads[f"_{i}"] = aux_outputs
            heads["_pre"] = outputs["pre_outputs"]
            heads["_enc"] = outputs["enc_outputs"]

        indices = {
            suffix: self.matcher(head, targets) for suffix, head in heads.items()
        }
        # All heads learn the keypoints of all matches.
        keypoint_indices = _get_union_indices(list(indices.values()))
        device = outputs["pred_logits"].device
        num_matches = _get_mean_across_devices(
            sum(len(query_index) for query_index, _ in keypoint_indices),
            world_size=world_size,
            device=device,
        )
        num_targets = _get_mean_across_devices(
            sum(len(target) for target in targets),
            world_size=world_size,
            device=device,
        )

        losses = {}
        for suffix, head in heads.items():
            losses[f"loss_vfl{suffix}"] = self._get_class_loss(
                head, targets, indices=indices[suffix], normalizer=num_targets
            )
            l1_loss, oks_loss = self._get_keypoint_losses(
                head, targets, indices=keypoint_indices, normalizer=num_matches
            )
            losses[f"loss_keypoints{suffix}"] = l1_loss
            losses[f"loss_oks{suffix}"] = oks_loss

        if denoising is not None:
            dn_indices = [
                denoising.get_positive_indices(num_targets=len(target))
                for target in targets
            ]
            dn_heads = {
                f"_dn_{i}": dn_outputs
                for i, dn_outputs in enumerate(outputs["dn_outputs"])
            }
            dn_heads["_dn_pre"] = outputs["dn_pre_outputs"]
            normalizer = num_targets * denoising.num_groups
            for suffix, head in dn_heads.items():
                losses[f"loss_vfl{suffix}"] = self._get_class_loss(
                    head, targets, indices=dn_indices, normalizer=normalizer
                )
                l1_loss, oks_loss = self._get_keypoint_losses(
                    head, targets, indices=dn_indices, normalizer=normalizer
                )
                losses[f"loss_keypoints{suffix}"] = l1_loss
                losses[f"loss_oks{suffix}"] = oks_loss

        return {
            name: loss * self.weight_dict[_get_loss_type(name)]
            for name, loss in losses.items()
        }

    def _get_class_loss(
        self,
        outputs: dict[str, Any],
        targets: Sequence[KeypointTargets],
        indices: _Indices,
        normalizer: float,
    ) -> Tensor:
        logits = outputs["pred_logits"]
        keypoints, target, query_index = _select_matches(outputs, targets, indices)
        oks = self._get_oks(keypoints.detach(), target)

        is_target = torch.zeros_like(logits)
        is_target[(*query_index, target.labels)] = 1.0
        target_scores = torch.zeros_like(logits)
        target_scores[(*query_index, target.labels)] = oks

        scores = logits.detach().sigmoid()
        weight = self.alpha * scores.pow(self.gamma) * (1 - is_target) + target_scores
        loss = F.binary_cross_entropy_with_logits(
            logits, target_scores, weight=weight, reduction="sum"
        )
        return loss / normalizer

    def _get_keypoint_losses(
        self,
        outputs: dict[str, Any],
        targets: Sequence[KeypointTargets],
        indices: _Indices,
        normalizer: float,
    ) -> tuple[Tensor, Tensor]:
        keypoints, target, _ = _select_matches(outputs, targets, indices)
        l1_loss = (keypoints - target.keypoints).abs() * target.is_labeled[..., None]
        oks_loss = 1 - self._get_oks(keypoints, target)
        return l1_loss.sum() / normalizer, oks_loss.sum() / normalizer

    def _get_oks(self, keypoints: Tensor, target: KeypointTargets) -> Tensor:
        return compute_oks(
            keypoints=keypoints,
            target_keypoints=target.keypoints,
            is_labeled=target.is_labeled,
            areas=target.areas,
            sigmas=self.sigmas,
        )


def _select_matches(
    outputs: dict[str, Any], targets: Sequence[KeypointTargets], indices: _Indices
) -> tuple[Tensor, KeypointTargets, tuple[Tensor, Tensor]]:
    """Returns the matched keypoints, their targets, and the image and query indices."""
    keypoints = outputs["pred_keypoints"]
    device = keypoints.device
    image_index = torch.cat(
        [torch.full_like(index, i) for i, (index, _) in enumerate(indices)]
    ).to(device)
    query_index = torch.cat([index for index, _ in indices]).to(device)
    target = concatenate_targets(
        [
            target.select(target_index.to(device))
            for target, (_, target_index) in zip(targets, indices)
        ]
    )
    return keypoints[image_index, query_index], target, (image_index, query_index)


def _get_union_indices(
    indices_per_head: Sequence[_Indices],
) -> list[tuple[Tensor, Tensor]]:
    """Returns the matches of all heads for every image.

    A query that is matched with multiple targets keeps the most common one.
    """
    results = []
    for image_indices in zip(*indices_per_head):
        pairs = torch.cat([torch.stack(pair, dim=1) for pair in image_indices])
        unique_pairs, counts = torch.unique(pairs, dim=0, return_counts=True)
        order = counts.argsort(descending=True, stable=True)
        query_to_target: dict[int, int] = {}
        for query_index, target_index in unique_pairs[order].tolist():
            query_to_target.setdefault(query_index, target_index)
        results.append(
            (
                torch.tensor(list(query_to_target.keys()), dtype=torch.long),
                torch.tensor(list(query_to_target.values()), dtype=torch.long),
            )
        )
    return results


def _get_mean_across_devices(
    value: int, world_size: int, device: torch.device
) -> float:
    """Returns the mean over all processes, but at least 1."""
    mean = torch.tensor([value], dtype=torch.float, device=device)
    if is_dist_available_and_initialized():  # type: ignore[no-untyped-call]
        torch.distributed.all_reduce(mean)
    return max(1.0, mean.item() / world_size)


def _get_loss_type(name: str) -> str:
    """Removes the suffix, e.g. ``"loss_vfl_dn_0"`` becomes ``"loss_vfl"``."""
    return "_".join(name.split("_")[:2])
