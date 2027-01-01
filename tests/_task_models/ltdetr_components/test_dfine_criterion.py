#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
import torch
from torch import Tensor

from lightly_train._task_models.box_ops import (
    box_cxcywh_to_xyxy,
    box_iou_aligned,
    generalized_box_iou_aligned,
)
from lightly_train._task_models.ltdetr_components.denoising import (
    get_contrastive_denoising_queries,
)
from lightly_train._task_models.ltdetr_components.dfine_criterion import (
    DFINECriterion,
    _Matches,
)
from lightly_train._task_models.ltdetr_components.dfine_utils import bbox2distance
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

    @pytest.mark.parametrize(
        "num_targets",
        [[0, 0], [1, 1], [0, 1, 4], [12, 3, 0]],
        ids=["empty", "one", "uneven", "more_targets_than_queries"],
    )
    @pytest.mark.parametrize(
        "class_loss, boxes_weight_format",
        [("vfl", None), ("vfl", "iou"), ("vfl", "giou"), ("focal", None)],
    )
    def test_forward__matches_reference(
        self,
        num_targets: list[int],
        class_loss: str,
        boxes_weight_format: str | None,
    ) -> None:
        torch.manual_seed(0)
        outputs, targets = _create_training_batch(num_targets)

        losses = _create_criterion(
            losses=[class_loss, "boxes", "local"],
            boxes_weight_format=boxes_weight_format,
        )(outputs, targets, world_size=1)

        expected = _losses_reference(outputs, targets, class_loss, boxes_weight_format)
        assert losses.keys() == expected.keys()
        for name in expected:
            torch.testing.assert_close(losses[name], expected[name])
        # The last denoising layer is its own teacher.
        assert losses["loss_ddf_dn_1"] == 0
        for grad, expected_grad in zip(
            _grads(losses, outputs), _grads(expected, outputs)
        ):
            torch.testing.assert_close(grad, expected_grad)

    @pytest.mark.parametrize("change", ["class_agnostic", "different_teachers"])
    def test_forward__matches_reference__changed_outputs(self, change: str) -> None:
        torch.manual_seed(0)
        outputs, targets = _create_training_batch([0, 1, 4])
        if change == "class_agnostic":
            outputs["enc_meta"]["class_agnostic"] = True
        else:
            first, second = outputs["aux_outputs"]
            first["teacher_corners"] = second["pred_corners"]
            first["teacher_logits"] = second["pred_logits"]

        losses = _create_criterion()(outputs, targets, world_size=1)

        expected = _losses_reference(outputs, targets)
        assert losses.keys() == expected.keys()
        for name in expected:
            torch.testing.assert_close(losses[name], expected[name])

    def test_forward__bf16(self) -> None:
        torch.manual_seed(0)
        outputs, targets = _create_training_batch([0, 1, 4])
        names = ("pred_logits", "pred_corners", "teacher_logits", "teacher_corners")
        bf16 = _map_layers(outputs, lambda k, v: v.bfloat16() if k in names else v)
        fp32 = _map_layers(bf16, lambda k, v: v.float() if k in names else v)
        criterion = _create_criterion()

        with torch.autocast("cpu", dtype=torch.bfloat16):
            losses = criterion(bf16, targets, world_size=1)

        expected = criterion(fp32, targets, world_size=1)
        assert losses.keys() == expected.keys()
        for name in expected:
            torch.testing.assert_close(
                losses[name].float(), expected[name], rtol=0.03, atol=1e-3
            )

    def test_forward__nan_only_affects_its_layer(self) -> None:
        torch.manual_seed(0)
        outputs, targets = _create_training_batch([0, 1, 4])
        criterion = _create_criterion()
        expected = criterion(outputs, targets, world_size=1)
        aux_output = outputs["aux_outputs"][0]
        aux_output["pred_corners"] = torch.full_like(
            aux_output["pred_corners"], torch.nan
        )

        losses = criterion(outputs, targets, world_size=1)

        for name in expected:
            if name in ("loss_fgl_aux_0", "loss_ddf_aux_0"):
                assert losses[name] == 0
            else:
                torch.testing.assert_close(losses[name], expected[name])

    def test_forward__world_size(self) -> None:
        torch.manual_seed(0)
        outputs, targets = _create_training_batch([0, 1, 4])
        criterion = _create_criterion()
        # Without torch.distributed, the targets of this process are the total.
        one = criterion(outputs, targets, world_size=1)
        two = criterion(outputs, targets, world_size=2)
        for name in one:
            scale = 1 if "loss_ddf" in name else 2
            torch.testing.assert_close(two[name], one[name] * scale)

    def test_forward__unknown_loss(self) -> None:
        outputs, targets = _create_training_batch([1])
        with pytest.raises(ValueError, match="Unknown loss 'unknown'"):
            _create_criterion(losses=["unknown"])(outputs, targets, world_size=1)

    def test_forward__wrong_number_of_classes(self) -> None:
        outputs, targets = _create_training_batch([1])
        outputs["pred_logits"] = outputs["pred_logits"][..., :4]
        with pytest.raises(ValueError, match="Expected logits with 5 classes"):
            _create_criterion()(outputs, targets, world_size=1)

    def test_forward__layer_loss_gets_matches_of_its_layer(self) -> None:
        torch.manual_seed(0)
        outputs, targets = _create_training_batch([0, 1, 4])
        layers, indices, _ = _get_layers_and_indices(outputs, targets)
        num_groups = outputs["dn_meta"]["dn_num_group"]
        calls = []

        class Criterion(DFINECriterion):  # type: ignore[misc]
            def get_layer_loss(
                self,
                loss: str,
                outputs: dict[str, Tensor],
                targets: list[dict[str, Tensor]],
                indices: list[tuple[Tensor, Tensor]],
                num_boxes: float,
            ) -> dict[str, Tensor]:
                calls.append((outputs["pred_logits"], indices, num_boxes))
                return {
                    "loss_custom": torch.tensor(float(len(calls))),
                    "loss_without_weight": torch.tensor(1.0),
                }

        criterion = Criterion(  # type: ignore[no-untyped-call]
            matcher=_create_criterion().matcher,
            weight_dict={"loss_custom": 2.0},
            losses=["custom"],
            num_classes=5,
        )
        losses = criterion(outputs, targets, world_size=1)

        assert losses == {
            "loss_custom" + suffix: 2.0 * (i + 1) for i, suffix in enumerate(layers)
        }
        for (suffix, layer), call in zip(layers.items(), calls):
            logits, layer_indices, num_boxes = call
            assert logits is layer["pred_logits"]
            assert num_boxes == (5 * num_groups if "_dn" in suffix else 5)
            for (src, tgt), (expected_src, expected_tgt) in zip(
                layer_indices, indices[suffix]
            ):
                assert src.tolist() == expected_src.tolist()
                assert tgt.tolist() == expected_tgt.tolist()


class TestMatches:
    def test_sum_per_layer(self) -> None:
        targets = [
            {"labels": torch.tensor([3, 1]), "boxes": torch.rand(2, 4)},
            {"labels": torch.tensor([2]), "boxes": torch.rand(1, 4)},
        ]
        two = torch.tensor([0, 1])
        one = torch.tensor([0])

        matches = _Matches.from_indices([(two, two), (one, one)] * 2, targets)
        assert matches.batch_idx.tolist() == [0, 0, 1, 2, 2, 3]
        assert matches.labels.tolist() == [3, 1, 2, 3, 1, 2]
        assert matches.sum_per_layer(torch.arange(6)).tolist() == [3, 12]
        assert matches.for_layers(1).labels.tolist() == [3, 1, 2]

        uneven = _Matches.from_indices(
            [(two, two), (one, one), (one, one), (one, one)], targets
        )
        with pytest.raises(ValueError, match="same number of matches"):
            uneven.sum_per_layer(torch.arange(5))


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
            "loss_focal": 1.0,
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
            "pred_logits": torch.randn(batch_size, num_queries, 5).requires_grad_(),
            "pred_boxes": boxes.requires_grad_(),
        }

    def layers(num_layers: int, num_queries: int) -> list[dict[str, Tensor]]:
        # All layers of the decoder have the same reference points.
        ref_points = 0.1 + 0.8 * torch.rand(batch_size, num_queries, 4)
        return [
            {
                **layer(num_queries),
                "pred_corners": torch.randn(
                    batch_size, num_queries, 4 * 33
                ).requires_grad_(),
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


def _losses_reference(
    outputs: dict[str, Any],
    targets: list[dict[str, Tensor]],
    class_loss: str = "vfl",
    boxes_weight_format: str | None = None,
) -> dict[str, Tensor]:
    """Computes all losses layer by layer, image by image and query by query."""
    layers, indices, indices_boxes = _get_layers_and_indices(outputs, targets)
    num_boxes = max(sum(len(t["labels"]) for t in targets), 1)
    num_pos = sum(len(src) for src, _ in indices_boxes[""])
    num_neg = outputs["pred_logits"].shape[:2].numel() - num_pos
    weight_dict = _create_criterion().weight_dict
    losses = {}
    for suffix, layer in layers.items():
        is_dn = suffix.startswith("_dn")
        num_box_matches = max(sum(len(src) for src, _ in indices_boxes[suffix]), 1)
        class_agnostic = "_enc" in suffix and outputs["enc_meta"]["class_agnostic"]
        layer_losses = {
            f"loss_{class_loss}": _class_loss_reference(
                layer,
                targets,
                indices[suffix],
                class_loss,
                boxes_weight_format,
                class_agnostic,
            )
            / (num_box_matches if is_dn else num_boxes),
            "loss_bbox": torch.tensor(0.0),
            "loss_giou": torch.tensor(0.0),
        }
        if "pred_corners" in layer:
            layer_losses["loss_fgl"] = torch.tensor(0.0)
        for i, (src, tgt) in enumerate(indices_boxes[suffix]):
            for query, target in zip(src.tolist(), tgt.tolist()):
                box = layer["pred_boxes"][i, query]
                target_box = targets[i]["boxes"][target]
                iou, giou = _iou_and_giou(box, target_box)
                box_weight = {None: 1.0, "iou": iou.detach(), "giou": giou.detach()}
                match_losses = {
                    "loss_bbox": (box - target_box).abs().sum(),
                    "loss_giou": (1 - giou) * box_weight[boxes_weight_format],
                }
                if "pred_corners" in layer:
                    match_losses["loss_fgl"] = iou.detach() * _fgl_reference(
                        layer["pred_corners"][i, query].reshape(4, -1),
                        ref_points=layer["ref_points"][i, query],
                        target_box=target_box,
                        up=outputs["up"],
                        reg_scale=outputs["reg_scale"],
                    )
                for name, value in match_losses.items():
                    layer_losses[name] = layer_losses[name] + value / num_box_matches
        if "teacher_corners" in layer:
            layer_losses["loss_ddf"] = _ddf_loss_reference(
                layer, targets, indices_boxes[suffix], (num_pos**0.5, num_neg**0.5)
            )
        losses.update(
            {name + suffix: v * weight_dict[name] for name, v in layer_losses.items()}
        )
    return losses


def _iou_and_giou(box: Tensor, target_box: Tensor) -> tuple[Tensor, Tensor]:
    box, target_box = box_cxcywh_to_xyxy(box), box_cxcywh_to_xyxy(target_box)
    return (
        box_iou_aligned(box, target_box),
        generalized_box_iou_aligned(box, target_box),
    )


def _class_loss_reference(
    layer: dict[str, Tensor],
    targets: list[dict[str, Tensor]],
    indices: list[tuple[Tensor, Tensor]],
    class_loss: str,
    boxes_weight_format: str | None,
    class_agnostic: bool,
) -> Tensor:
    """Computes the sum of the VFL or focal loss with alpha=0.2 and gamma=2."""
    logits = layer["pred_logits"]
    is_target = torch.zeros_like(logits)
    score = torch.zeros_like(logits)
    for i, (src, tgt) in enumerate(indices):
        for query, target in zip(src.tolist(), tgt.tolist()):
            label = 0 if class_agnostic else int(targets[i]["labels"][target])
            iou, giou = _iou_and_giou(
                layer["pred_boxes"][i, query].detach(), targets[i]["boxes"][target]
            )
            is_target[i, query, label] = 1
            score[i, query, label] = giou if boxes_weight_format == "giou" else iou
    if class_loss == "focal":
        prob = logits.sigmoid()
        positive = -0.2 * (1 - prob) ** 2 * prob.log() * is_target
        negative = -0.8 * prob**2 * (1 - prob).log() * (1 - is_target)
        loss: Tensor = (positive + negative).sum()
        return loss
    prob = logits.sigmoid()
    weight = 0.2 * prob.detach() ** 2 * (1 - is_target) + score
    entropy = -(score * prob.log() + (1 - score) * (1 - prob).log())
    loss = (weight * entropy).sum()
    return loss


def _fgl_reference(
    corners: Tensor,
    ref_points: Tensor,
    target_box: Tensor,
    up: Tensor,
    reg_scale: Tensor,
) -> Tensor:
    """Computes the FGL loss of the four edges of a box without the IoU weight."""
    left, weight_right, weight_left = bbox2distance(
        ref_points[None], box_cxcywh_to_xyxy(target_box)[None], 32, reg_scale, up
    )
    log_prob = corners.log_softmax(-1)
    loss = torch.tensor(0.0)
    for edge in range(4):
        index = int(left[edge])
        loss = loss - weight_left[edge] * log_prob[edge, index]
        loss = loss - weight_right[edge] * log_prob[edge, index + 1]
    return loss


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
            weight = layer["teacher_logits"][i, query].detach().sigmoid().max()
            if query in src_to_tgt:
                weight = box_iou_aligned(
                    box_cxcywh_to_xyxy(layer["pred_boxes"][i, query]).detach(),
                    box_cxcywh_to_xyxy(targets[i]["boxes"][src_to_tgt[query]]),
                )
            pred = layer["pred_corners"][i, query].reshape(4, -1) / temperature
            teacher = (
                layer["teacher_corners"][i, query].detach().reshape(4, -1) / temperature
            )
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
    return loss / (pos_neg_weights[0] + pos_neg_weights[1])


def _map_layers(
    outputs: dict[str, Any], function: Callable[[str, Tensor], Tensor]
) -> dict[str, Any]:
    """Applies a function to all tensors of all layers."""
    mapped: dict[str, Any] = {}
    for name, value in outputs.items():
        if isinstance(value, Tensor):
            mapped[name] = function(name, value)
        elif isinstance(value, list):
            mapped[name] = [_map_layers(layer, function) for layer in value]
        elif name.endswith("pre_outputs"):
            mapped[name] = _map_layers(value, function)
        else:
            mapped[name] = value
    return mapped


def _grads(losses: dict[str, Tensor], outputs: dict[str, Any]) -> list[Tensor]:
    """Returns the gradients of the predictions of all layers."""
    predictions: list[Tensor] = []

    def add(name: str, value: Tensor) -> Tensor:
        if name.startswith("pred_"):
            predictions.append(value)
        return value

    _map_layers(outputs, add)
    grads = torch.autograd.grad(
        sum(losses.values()),  # type: ignore[arg-type]
        predictions,
        allow_unused=True,
    )
    return [
        torch.zeros_like(value) if grad is None else grad
        for grad, value in zip(grads, predictions)
    ]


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
