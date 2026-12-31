#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

from typing import Any

import pytest
import torch

from lightly_train._task_models.keypoint_detection_components.criterion import (
    KeypointDetectionCriterion,
    _get_union_indices,
)
from lightly_train._task_models.keypoint_detection_components.denoising import (
    get_keypoint_denoising_queries,
)
from lightly_train._task_models.keypoint_detection_components.matcher import (
    KeypointHungarianMatcher,
)
from lightly_train._task_models.keypoint_detection_components.targets import (
    KeypointTargets,
)

_SIGMAS = [0.1, 0.1]


def _create_criterion() -> KeypointDetectionCriterion:
    return KeypointDetectionCriterion(
        matcher=KeypointHungarianMatcher(
            sigmas=_SIGMAS,
            cost_class=2.0,
            cost_keypoints=10.0,
            cost_oks=4.0,
            alpha=0.25,
            gamma=2.0,
        ),
        sigmas=_SIGMAS,
        weight_dict={"loss_vfl": 2.0, "loss_keypoints": 10.0, "loss_oks": 4.0},
        alpha=0.25,
        gamma=2.0,
    )


def _create_target(num_targets: int) -> KeypointTargets:
    return KeypointTargets(
        labels=torch.zeros(num_targets, dtype=torch.long),
        boxes=torch.rand(num_targets, 4),
        keypoints=torch.rand(num_targets, 2, 2),
        is_labeled=torch.ones(num_targets, 2),
        areas=torch.full((num_targets,), 0.1),
    )


def _create_head(num_queries: int) -> dict[str, Any]:
    return {
        "pred_logits": torch.randn(2, num_queries, 3, requires_grad=True),
        "pred_keypoints": torch.rand(2, num_queries, 2, 2, requires_grad=True),
    }


class TestKeypointDetectionCriterion:
    def test_forward__perfect_predictions(self) -> None:
        target = _create_target(2)
        logits = torch.full((1, 4, 3), -20.0)
        logits[0, :2, 0] = 20.0
        keypoints = torch.cat([target.keypoints, torch.rand(2, 2, 2)])[None]

        losses = _create_criterion()(
            {"pred_logits": logits, "pred_keypoints": keypoints},
            [target],
            denoising=None,
            world_size=1,
        )

        assert set(losses) == {"loss_vfl", "loss_keypoints", "loss_oks"}
        for loss in losses.values():
            assert loss.item() == pytest.approx(0.0, abs=1e-4)

    def test_forward__keypoint_losses(self) -> None:
        target = _create_target(1)
        target.is_labeled[0, 1] = 0.0
        # The error of the unlabeled keypoint does not count.
        keypoints = target.keypoints + torch.tensor([[0.02, 0.03], [0.5, 0.5]])

        losses = _create_criterion()(
            {"pred_logits": torch.zeros(1, 1, 3), "pred_keypoints": keypoints[None]},
            [target],
            denoising=None,
            world_size=1,
        )

        assert losses["loss_keypoints"].item() == pytest.approx(10 * 0.05, abs=1e-5)
        oks = torch.tensor(-(0.02**2 + 0.03**2) / (2 * 0.2**2 * 0.1)).exp().item()
        assert losses["loss_oks"].item() == pytest.approx(4 * (1 - oks), abs=1e-4)

    # Images without targets must not break training.
    @pytest.mark.parametrize("num_targets", [(2, 0), (0, 0)])
    def test_forward__all_heads(self, num_targets: tuple[int, int]) -> None:
        targets = [_create_target(n) for n in num_targets]
        denoising = get_keypoint_denoising_queries(
            targets=targets,
            sigmas=torch.tensor(_SIGMAS),
            num_queries=5,
            num_classes=80,
            image_size=(64, 64),
        )
        num_denoising = denoising.labels.shape[1]
        outputs = {
            **_create_head(5),
            "aux_outputs": [_create_head(5)],
            "pre_outputs": _create_head(5),
            "enc_outputs": _create_head(5),
            "dn_outputs": [_create_head(num_denoising), _create_head(num_denoising)],
            "dn_pre_outputs": _create_head(num_denoising),
        }

        losses = _create_criterion()(
            outputs, targets, denoising=denoising, world_size=1
        )

        suffixes = ["", "_0", "_pre", "_enc", "_dn_0", "_dn_1", "_dn_pre"]
        assert set(losses) == {
            f"{name}{suffix}"
            for name in ["loss_vfl", "loss_keypoints", "loss_oks"]
            for suffix in suffixes
        }
        total_loss = sum(losses.values())
        assert isinstance(total_loss, torch.Tensor)
        assert total_loss.isfinite()
        total_loss.backward()  # type: ignore[no-untyped-call]
        # DDP requires a gradient for all heads.
        for head in [
            outputs,
            outputs["pre_outputs"],
            outputs["enc_outputs"],
            outputs["dn_pre_outputs"],
            *outputs["aux_outputs"],
            *outputs["dn_outputs"],
        ]:
            assert head["pred_logits"].grad is not None
            assert head["pred_keypoints"].grad is not None


def test__get_union_indices() -> None:
    def indices(pairs: list[tuple[int, int]]) -> list[tuple[torch.Tensor, ...]]:
        query_index, target_index = torch.tensor(pairs).T
        return [(query_index, target_index)]

    # Query 0 is matched with target 1 twice and with target 0 once.
    ((query_index, target_index),) = _get_union_indices(
        [
            indices([(0, 0), (3, 1)]),  # type: ignore[list-item]
            indices([(0, 1), (2, 0)]),  # type: ignore[list-item]
            indices([(0, 1), (3, 0)]),  # type: ignore[list-item]
            indices([(3, 1)]),  # type: ignore[list-item]
        ]
    )

    assert dict(zip(query_index.tolist(), target_index.tolist())) == {0: 1, 2: 0, 3: 1}
