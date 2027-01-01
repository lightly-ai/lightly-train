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
from torch import Tensor

from lightly_train._task_models.ltdetr_components.dfine_criterion import DFINECriterion
from lightly_train._task_models.ltdetr_components.matcher import HungarianMatcher


class TestDFINECriterion:
    @pytest.mark.parametrize(
        "num_targets",
        [[0], [1], [40], [80], [0, 1, 7, 40]],
        ids=["empty", "one", "many", "more_targets_than_queries", "uneven"],
    )
    @pytest.mark.parametrize("num_layers", [1, 3, 6])
    def test__get_go_indices__matches_reference(
        self, num_targets: list[int], num_layers: int
    ) -> None:
        torch.manual_seed(0)
        criterion = DFINECriterion(matcher=None, weight_dict={}, losses=[])  # type: ignore[no-untyped-call]
        # With 50 queries, the first and the last layer agree on all pairs. The other
        # layers match some queries to different targets.
        layers = [
            [
                (torch.randperm(50)[:n].sort()[0], torch.randperm(n)[:50])
                for n in num_targets
            ]
            for _ in range(num_layers)
        ]
        layers[-1] = layers[0]

        indices = criterion._get_go_indices(layers[0], layers[1:])  # type: ignore[no-untyped-call]

        assert len(indices) == len(num_targets)
        for i, (src, tgt) in enumerate(indices):
            expected = _merge_matches_reference([layer[i] for layer in layers])
            assert src.dtype == tgt.dtype == torch.int64
            assert list(zip(src.tolist(), tgt.tolist())) == expected

    def test__get_go_indices__keeps_most_frequent_target(self) -> None:
        criterion = DFINECriterion(matcher=None, weight_dict={}, losses=[])  # type: ignore[no-untyped-call]
        # Query 0 is matched to target 1 once and to target 2 twice.
        layers = [
            [(torch.tensor([0, 3]), torch.tensor([1, 0]))],
            [(torch.tensor([0]), torch.tensor([2]))],
            [(torch.tensor([0]), torch.tensor([2]))],
        ]

        ((src, tgt),) = criterion._get_go_indices(layers[0], layers[1:])  # type: ignore[no-untyped-call]

        assert dict(zip(src.tolist(), tgt.tolist())) == {0: 2, 3: 0}

    @pytest.mark.parametrize(
        "num_targets",
        [[0, 0], [1, 1], [0, 1, 4], [12, 3, 0]],
        ids=["empty", "one", "uneven", "more_targets_than_queries"],
    )
    @pytest.mark.parametrize("nan_boxes", [True, False])
    def test_forward__matches_per_image_reference(
        self, num_targets: list[int], nan_boxes: bool
    ) -> None:
        torch.manual_seed(0)
        batch_size = len(num_targets)
        outputs = {
            "pred_logits": torch.randn(batch_size, 10, 5),
            "pred_boxes": 0.1 + 0.8 * torch.rand(batch_size, 10, 4),
            "pred_corners": torch.randn(batch_size, 10, 4 * 33),
            "ref_points": 0.1 + 0.8 * torch.rand(batch_size, 10, 4),
            "up": torch.tensor([0.5]),
            "reg_scale": torch.tensor([4.0]),
        }
        if nan_boxes:
            outputs["pred_boxes"][-1, :3] = torch.nan
        outputs["pred_boxes"].requires_grad_()
        targets = [
            {
                "labels": torch.randint(0, 5, (n,)),
                "boxes": 0.1 + 0.8 * torch.rand(n, 4),
            }
            for n in num_targets
        ]
        weight_dict = {
            "loss_vfl": 1.0,
            "loss_bbox": 5.0,
            "loss_giou": 2.0,
            "loss_fgl": 0.15,
        }
        criterion = DFINECriterion(  # type: ignore[no-untyped-call]
            matcher=HungarianMatcher(  # type: ignore[no-untyped-call]
                weight_dict={"cost_class": 2.0, "cost_bbox": 5.0, "cost_giou": 2.0},
                use_focal_loss=True,
            ),
            weight_dict=weight_dict,
            losses=["vfl", "boxes", "local"],
            num_classes=5,
        )

        losses = criterion(outputs, targets, world_size=1)
        # The losses are normalized by the number of targets, but at least by 1.
        expected = {name: torch.tensor(0.0) for name in weight_dict}
        for i, num_target in enumerate(num_targets):
            image_losses = criterion(
                {k: v[i : i + 1] if v.ndim > 1 else v for k, v in outputs.items()},
                [targets[i]],
                world_size=1,
            )
            scale = max(num_target, 1) / max(sum(num_targets), 1)
            for name, loss in image_losses.items():
                expected[name] = expected[name] + loss * scale

        assert losses.keys() == weight_dict.keys()
        for name in weight_dict:
            torch.testing.assert_close(losses[name], expected[name])
        torch.testing.assert_close(
            _box_grad(losses, outputs), _box_grad(expected, outputs)
        )


def _box_grad(losses: dict[str, Tensor], outputs: dict[str, Tensor]) -> Tensor:
    return torch.autograd.grad(sum(losses.values()), outputs["pred_boxes"])[0]  # type: ignore[arg-type]


def _merge_matches_reference(
    matches: list[tuple[Tensor, Tensor]],
) -> list[tuple[int, int]]:
    """Merges the matches of one image: one target per query, most frequent pair first."""
    pairs = torch.cat([torch.stack(match, dim=1) for match in matches])
    unique, counts = torch.unique(pairs, return_counts=True, dim=0)
    merged: dict[int, int] = {}
    # The order of pairs with equal counts depends on torch.argsort.
    for i in torch.argsort(counts, descending=True):
        src, tgt = unique[i].tolist()
        if src not in merged:
            merged[src] = tgt
    return list(merged.items())
