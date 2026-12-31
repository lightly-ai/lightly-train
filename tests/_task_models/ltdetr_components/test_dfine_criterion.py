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
from torch import Tensor

from lightly_train._task_models.box_ops import box_cxcywh_to_xyxy, box_iou_aligned
from lightly_train._task_models.ltdetr_components.denoising import (
    get_contrastive_denoising_queries,
)
from lightly_train._task_models.ltdetr_components.dfine_criterion import DFINECriterion
from lightly_train._task_models.ltdetr_components.matcher import HungarianMatcher


class TestDFINECriterion:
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

    @pytest.mark.parametrize(
        "num_targets",
        [[0, 0], [1, 1], [0, 1, 4], [12, 3, 0]],
        ids=["empty", "one", "uneven", "more_targets_than_queries"],
    )
    @pytest.mark.parametrize("boxes_weight_format", [None, "iou", "giou"])
    def test_forward__all_layers_match_single_layers(
        self,
        num_targets: list[int],
        boxes_weight_format: str | None,
    ) -> None:
        torch.manual_seed(0)
        outputs, targets = _create_training_batch(num_targets)
        layers, indices, indices_boxes = _get_layers_and_indices(outputs, targets)

        losses = _create_criterion(boxes_weight_format=boxes_weight_format)(
            outputs, targets, world_size=1
        )

        expected = {}
        for suffix, layer in layers.items():
            # The outputs of a single layer without auxiliary outputs.
            layer = {
                **{k: v for k, v in layer.items() if k.startswith(("pred_", "ref_"))},
                "up": outputs["up"],
                "reg_scale": outputs["reg_scale"],
            }
            # The losses of a single layer are normalized by the number of targets. The
            # losses of the denoising queries and the box losses of all layers are
            # normalized by the number of matches.
            num_boxes = max(sum(num_targets), 1)
            num_matches = max(sum(len(src) for src, _ in indices_boxes[suffix]), 1)
            loss_vfl = _create_criterion(
                losses=["vfl"],
                boxes_weight_format=boxes_weight_format,
                matcher=_FixedMatcher(indices[suffix]),
            )(layer, targets, world_size=1)["loss_vfl"]
            if suffix.startswith("_dn"):
                loss_vfl = loss_vfl * num_boxes / num_matches
            expected["loss_vfl" + suffix] = loss_vfl
            box_losses = _create_criterion(
                losses=["boxes", "local"],
                boxes_weight_format=boxes_weight_format,
                matcher=_FixedMatcher(indices_boxes[suffix]),
            )(layer, targets, world_size=1)
            expected.update(
                {k + suffix: v * num_boxes / num_matches for k, v in box_losses.items()}
            )

        assert {k for k in losses if "loss_ddf" not in k} == expected.keys()
        for name, value in expected.items():
            torch.testing.assert_close(losses[name], value)
        torch.testing.assert_close(
            _box_grad({k: losses[k] for k in expected}, outputs),
            _box_grad(expected, outputs),
        )

    @pytest.mark.parametrize(
        "num_targets",
        [[0, 0], [1, 1], [0, 1, 4], [12, 3, 0]],
        ids=["empty", "one", "uneven", "more_targets_than_queries"],
    )
    def test_forward__ddf_matches_reference(self, num_targets: list[int]) -> None:
        torch.manual_seed(0)
        outputs, targets = _create_training_batch(num_targets)
        layers, _, indices_boxes = _get_layers_and_indices(outputs, targets)

        losses = _create_criterion()(outputs, targets, world_size=1)

        num_pos = 4 * sum(len(src) for src, _ in indices_boxes[""])
        num_neg = 4 * outputs["pred_logits"].shape[:2].numel() - num_pos
        pos_neg_weights = (num_pos**0.5, num_neg**0.5)
        expected = {
            "loss_ddf" + suffix: _ddf_loss_reference(
                layer, targets, indices_boxes[suffix], pos_neg_weights
            )
            for suffix, layer in layers.items()
            if "teacher_corners" in layer
        }
        # The last denoising layer is the teacher and has no loss.
        expected["loss_ddf_dn_1"] = torch.tensor(0.0)
        assert {k for k in losses if "loss_ddf" in k} == expected.keys()
        for name, value in expected.items():
            torch.testing.assert_close(losses[name], value)

    def test_forward__unknown_loss(self) -> None:
        outputs, targets = _create_training_batch([1])
        with pytest.raises(ValueError, match="Unknown loss 'unknown'"):
            _create_criterion(losses=["unknown"])(outputs, targets, world_size=1)


class _FixedMatcher(torch.nn.Module):
    """Returns the given matches, to compute the losses of a single layer."""

    def __init__(self, indices: list[tuple[Tensor, Tensor]]) -> None:
        super().__init__()
        self.indices = indices

    def forward(
        self, outputs: dict[str, Tensor], targets: list[dict[str, Tensor]]
    ) -> dict[str, list[tuple[Tensor, Tensor]]]:
        return {"indices": self.indices}


def _create_criterion(
    losses: list[str] | None = None,
    boxes_weight_format: str | None = None,
    matcher: torch.nn.Module | None = None,
) -> DFINECriterion:
    if matcher is None:
        matcher = HungarianMatcher(  # type: ignore[no-untyped-call]
            weight_dict={"cost_class": 2.0, "cost_bbox": 5.0, "cost_giou": 2.0},
            use_focal_loss=True,
        )
    return DFINECriterion(  # type: ignore[no-untyped-call]
        matcher=matcher,
        weight_dict={
            "loss_vfl": 1.0,
            "loss_bbox": 5.0,
            "loss_giou": 2.0,
            "loss_fgl": 0.15,
            "loss_ddf": 1.5,
        },
        losses=["vfl", "boxes", "local"] if losses is None else losses,
        num_classes=5,
        boxes_weight_format=boxes_weight_format,
    )


def _create_training_batch(
    num_targets: list[int],
) -> tuple[dict[str, Any], list[dict[str, Tensor]]]:
    """Creates decoder outputs with 3 layers, 10 queries and denoising queries."""
    batch_size = len(num_targets)

    def layer(num_queries: int) -> dict[str, Tensor]:
        boxes = 0.1 + 0.8 * torch.rand(batch_size, num_queries, 4)
        return {
            "pred_logits": torch.randn(batch_size, num_queries, 5),
            "pred_boxes": boxes.requires_grad_(),
        }

    def layers(num_layers: int, num_queries: int) -> list[dict[str, Tensor]]:
        # All layers of the decoder have the same reference points.
        ref_points = 0.1 + 0.8 * torch.rand(batch_size, num_queries, 4)
        return [
            {
                **layer(num_queries),
                "pred_corners": torch.randn(batch_size, num_queries, 4 * 33),
                "ref_points": ref_points,
            }
            for _ in range(num_layers)
        ]

    def add_teacher(
        students: list[dict[str, Tensor]], teacher: dict[str, Tensor]
    ) -> list[dict[str, Tensor]]:
        return [
            {
                **student,
                "teacher_corners": teacher["pred_corners"],
                "teacher_logits": teacher["pred_logits"],
            }
            for student in students
        ]

    targets = [
        {"labels": torch.randint(0, 5, (n,)), "boxes": 0.1 + 0.8 * torch.rand(n, 4)}
        for n in num_targets
    ]
    denoising = get_contrastive_denoising_queries(  # type: ignore[no-untyped-call]
        targets=targets, num_classes=5, num_queries=10, num_denoising=20
    )
    assert denoising is not None
    num_denoising_queries = denoising.meta["dn_num_split"][0]
    *aux, last = layers(num_layers=3, num_queries=10)
    dn_layers = layers(num_layers=2, num_queries=num_denoising_queries)
    outputs = {
        **last,
        "up": torch.tensor([0.5]),
        "reg_scale": torch.tensor([4.0]),
        "aux_outputs": add_teacher(aux, teacher=last),
        "pre_outputs": layer(10),
        "enc_aux_outputs": [layer(10)],
        "enc_meta": {"class_agnostic": False},
        "dn_outputs": add_teacher(dn_layers, teacher=dn_layers[-1]),
        "dn_pre_outputs": layer(num_denoising_queries),
        "dn_meta": denoising.meta,
    }
    return outputs, targets


def _get_layers_and_indices(
    outputs: dict[str, Any], targets: list[dict[str, Tensor]]
) -> tuple[
    dict[str, dict[str, Tensor]],
    dict[str, list[tuple[Tensor, Tensor]]],
    dict[str, list[tuple[Tensor, Tensor]]],
]:
    """Returns the outputs and matches of every layer by the suffix of its losses.

    The first matches are for the classification loss, the second for the box losses.
    """
    criterion = _create_criterion()
    layers = {
        "": outputs,
        "_aux_0": outputs["aux_outputs"][0],
        "_aux_1": outputs["aux_outputs"][1],
        "_pre": outputs["pre_outputs"],
        "_enc_0": outputs["enc_aux_outputs"][0],
    }
    dn_layers = {
        "_dn_0": outputs["dn_outputs"][0],
        "_dn_1": outputs["dn_outputs"][1],
        "_dn_pre": outputs["dn_pre_outputs"],
    }
    indices = {
        suffix: criterion.matcher(layer, targets)["indices"]
        for suffix, layer in layers.items()
    }
    first, *others = indices.values()
    indices_go = criterion._get_go_indices(first, others)  # type: ignore[no-untyped-call]
    indices_dn = criterion.get_cdn_matched_indices(outputs["dn_meta"], targets)  # type: ignore[no-untyped-call]
    return (
        {**layers, **dn_layers},
        {**indices, **dict.fromkeys(dn_layers, indices_dn)},
        {**dict.fromkeys(layers, indices_go), **dict.fromkeys(dn_layers, indices_dn)},
    )


def _ddf_loss_reference(
    layer: dict[str, Tensor],
    targets: list[dict[str, Tensor]],
    indices: list[tuple[Tensor, Tensor]],
    pos_neg_weights: tuple[float, float],
) -> Tensor:
    """Computes the DDF loss of a single layer query by query."""
    temperature = 5
    losses: dict[bool, list[Tensor]] = {True: [], False: []}
    for i, (src, tgt) in enumerate(indices):
        src_to_tgt = dict(zip(src.tolist(), tgt.tolist()))
        for query in range(layer["pred_logits"].shape[1]):
            weight = layer["teacher_logits"][i, query].sigmoid().max()
            if query in src_to_tgt:
                weight = box_iou_aligned(
                    box_cxcywh_to_xyxy(layer["pred_boxes"][i, query]).detach(),
                    box_cxcywh_to_xyxy(targets[i]["boxes"][src_to_tgt[query]]),
                )
            pred = layer["pred_corners"][i, query].reshape(4, -1) / temperature
            teacher = layer["teacher_corners"][i, query].reshape(4, -1) / temperature
            divergence = teacher.softmax(-1) * (
                teacher.log_softmax(-1) - pred.log_softmax(-1)
            )
            losses[query in src_to_tgt].append(
                weight * temperature**2 * divergence.sum(-1).mean()
            )
    loss = torch.tensor(0.0)
    for is_matched, group_weight in zip([True, False], pos_neg_weights):
        if losses[is_matched]:
            loss = loss + group_weight * torch.stack(losses[is_matched]).mean()
    return 1.5 * loss / (pos_neg_weights[0] + pos_neg_weights[1])


def _box_grad(losses: dict[str, Tensor], outputs: dict[str, Tensor]) -> Tensor:
    return torch.autograd.grad(sum(losses.values()), outputs["pred_boxes"])[0]  # type: ignore[arg-type]
