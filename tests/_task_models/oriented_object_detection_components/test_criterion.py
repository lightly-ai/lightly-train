#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor

from lightly_train._task_models.oriented_object_detection_components.box_distances import (
    get_kld_loss,
)
from lightly_train._task_models.oriented_object_detection_components.criterion import (
    OrientedObjectDetectionCriterion,
)
from lightly_train._task_models.oriented_object_detection_components.denoising import (
    get_oriented_denoising_queries,
)
from lightly_train._task_models.oriented_object_detection_components.matcher import (
    OrientedHungarianMatcher,
)
from lightly_train._task_models.oriented_object_detection_components.targets import (
    OrientedTargets,
    to_longer_side_units,
)

_BOXES = torch.tensor([[0.3, 0.4, 0.2, 0.1, 0.25], [0.7, 0.6, 0.3, 0.1, 0.75]])


def _create_criterion() -> OrientedObjectDetectionCriterion:
    return OrientedObjectDetectionCriterion(
        matcher=OrientedHungarianMatcher(
            cost_class=2.0, cost_hausdorff=5.0, cost_kld=5.0, alpha=0.25, gamma=2.0
        ),
        weight_dict={"loss_focal": 1.0, "loss_l1": 5.0, "loss_kld": 5.0},
        alpha=0.75,
        gamma=2.0,
    )


def _create_head(num_queries: int = 6) -> dict[str, Tensor]:
    return {
        "pred_logits": torch.randn(2, num_queries, 3, requires_grad=True),
        "pred_boxes": (torch.rand(2, num_queries, 5) * 0.5 + 0.2).requires_grad_(),
    }


def _create_targets(num_targets: int = 2) -> list[OrientedTargets]:
    return [
        OrientedTargets(
            labels=torch.tensor([0, 2])[:num_targets], boxes=_BOXES[:num_targets]
        ),
        OrientedTargets(
            labels=torch.zeros(0, dtype=torch.long), boxes=torch.zeros(0, 5)
        ),
    ]


class TestOrientedObjectDetectionCriterion:
    def test_forward__perfect_predictions(self) -> None:
        head = _create_head()
        with torch.no_grad():
            head["pred_logits"].fill_(-20.0)
            head["pred_logits"][0, 4, 0] = 20.0
            head["pred_logits"][0, 1, 2] = 20.0
            head["pred_boxes"][0, 4] = _BOXES[0]
            head["pred_boxes"][0, 1] = _BOXES[1]

        losses = _create_criterion()(
            head, _create_targets(), denoising=None, image_size=(64, 128), world_size=1
        )

        assert set(losses) == {"loss_focal", "loss_l1", "loss_kld"}
        for loss in losses.values():
            torch.testing.assert_close(loss, torch.tensor(0.0), atol=1e-4, rtol=0)

    def test_forward__values(self) -> None:
        criterion = _create_criterion()
        criterion.weight_dict = {"loss_focal": 2.0, "loss_l1": 3.0, "loss_kld": 4.0}
        boxes = torch.cat([_BOXES, torch.full((2, 5), 0.01)])
        boxes[:2, 0] += 0.1
        image_size = (64, 128)

        losses = criterion(
            {"pred_logits": torch.zeros(1, 4, 3), "pred_boxes": boxes[None]},
            _create_targets()[:1],
            denoising=None,
            image_size=image_size,
            world_size=1,
        )

        # All losses are averaged over the 2 targets. There are 2 positive and 10
        # negative scores of 0.5.
        focal = 0.5**2 * math.log(2) * (2 * 0.75 + 10 * 0.25) / 2
        kld = get_kld_loss(
            to_longer_side_units(boxes[:2], image_size),
            to_longer_side_units(_BOXES, image_size),
        ).mean()
        torch.testing.assert_close(losses["loss_focal"], torch.tensor(2.0 * focal))
        torch.testing.assert_close(losses["loss_l1"], torch.tensor(3.0 * 0.1))
        torch.testing.assert_close(losses["loss_kld"], 4.0 * kld)

    def test_forward__all_heads(self) -> None:
        # Images without targets must not break training with DDP.
        for num_targets in (2, 0):
            targets = _create_targets(num_targets)
            denoising = get_oriented_denoising_queries(
                targets,
                num_classes=3,
                num_queries=6,
                num_denoising=4,
                label_noise_ratio=0.5,
                box_noise_scale=1.0,
                image_size=(64, 64),
            )
            assert denoising is not None
            num_denoising = denoising.labels.shape[1]
            heads = [_create_head() for _ in range(3)]
            dn_heads = [_create_head(num_denoising) for _ in range(2)]
            outputs: dict[str, Any] = {
                **heads[0],
                "aux_outputs": [heads[1]],
                "enc_aux_outputs": [heads[2]],
                "dn_aux_outputs": dn_heads,
            }

            losses = _create_criterion()(
                outputs,
                targets,
                denoising=denoising,
                image_size=(64, 64),
                world_size=1,
            )
            torch.stack(list(losses.values())).sum().backward()  # type: ignore[no-untyped-call]

            suffixes = ["", "_aux_0", "_enc_0", "_dn_0", "_dn_1"]
            assert set(losses) == {
                f"loss_{name}{suffix}"
                for name in ("focal", "l1", "kld")
                for suffix in suffixes
            }
            for head in [*heads, *dn_heads]:
                for output in head.values():
                    assert output.grad is not None
                    assert output.grad.isfinite().all()
