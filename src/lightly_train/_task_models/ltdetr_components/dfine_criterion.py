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
D-FINE: Redefine Regression Task of DETRs as Fine-grained Distribution Refinement
Copyright (c) 2024 The D-FINE Authors. All Rights Reserved.
---------------------------------------------------------------------------------
Modified from RT-DETR (https://github.com/lyuwenyu/RT-DETR)
Copyright (c) 2023 lyuwenyu. All Rights Reserved.
"""

# Modifications Copyright 2026 Lightly AG:
#  - Removed upstream registry hooks and adapted imports for LightlyTrain.
#  - Added explicit ``world_size`` forwarding for LightlyTrain's Fabric training loop.
#  - Supports validation-time loss computation when auxiliary outputs are absent.
#  - Added FP32 guards around bbox refinement for stability in mixed precision
#  - Compute the losses of all decoder layers at once instead of layer by layer
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.distributed
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torch import Tensor

from lightly_train._task_models.box_ops import (
    box_cxcywh_to_xyxy,
    box_iou_aligned,
    generalized_box_iou_aligned,
    sanitize_boxes_cxcywh_normalized,
)
from lightly_train._task_models.ltdetr_components.dfine_utils import (
    bbox2distance,
)
from lightly_train._task_models.ltdetr_components.dist_utils import (
    is_dist_available_and_initialized,
)


class DFINECriterion(nn.Module):
    """This class computes the loss for D-FINE."""

    def __init__(
        self,
        matcher,
        weight_dict,
        losses,
        alpha=0.2,
        gamma=2.0,
        num_classes=80,
        reg_max=32,
        boxes_weight_format=None,
        share_matched_indices=False,
    ):
        """Create the criterion.
        Parameters:
            matcher: module able to compute a matching between targets and proposals.
            weight_dict: dict containing as key the names of the losses and as values their relative weight.
            losses: list of all the losses to be applied. Available losses are vfl, focal, boxes and local.
                    Subclasses can add losses in get_layer_loss.
            num_classes: number of object categories, omitting the special no-object category.
            reg_max (int): Max number of the discrete bins in D-FINE.
            boxes_weight_format: format for boxes weight (iou, ).
        """
        super().__init__()
        self.num_classes = num_classes
        self.matcher = matcher
        self.weight_dict = weight_dict
        self.losses = losses
        self.boxes_weight_format = boxes_weight_format
        self.share_matched_indices = share_matched_indices
        self.alpha = alpha
        self.gamma = gamma
        self.reg_max = reg_max

    def loss_labels_focal(self, layers, matches, num_boxes):
        src_logits = _stack(layers, "pred_logits")
        target = torch.zeros_like(src_logits)
        target[matches.batch_idx, matches.src_idx, matches.labels] = 1
        loss = torchvision.ops.sigmoid_focal_loss(
            src_logits, target, self.alpha, self.gamma, reduction="none"
        )
        return {"loss_focal": _sum_per_layer(loss, len(layers)) / num_boxes}

    def loss_labels_vfl(self, layers, matches, num_boxes):
        ious = self._get_boxes_weight(layers, matches)
        if ious is None:
            ious = _matched_iou(layers, matches)

        src_logits = _stack(layers, "pred_logits")
        idx = (matches.batch_idx, matches.src_idx, matches.labels)
        target = torch.zeros_like(src_logits)
        target[idx] = 1
        target_score = torch.zeros_like(src_logits)
        target_score[idx] = ious.to(target_score.dtype)

        pred_score = F.sigmoid(src_logits).detach()
        weight = self.alpha * pred_score.pow(self.gamma) * (1 - target) + target_score

        loss = F.binary_cross_entropy_with_logits(
            src_logits, target_score, weight=weight, reduction="none"
        )
        return {"loss_vfl": _sum_per_layer(loss, len(layers)) / num_boxes}

    def loss_boxes(self, layers, matches, num_boxes):
        """Compute the losses related to the bounding boxes, the L1 regression loss and the GIoU loss.
        The target boxes are expected in format (center_x, center_y, w, h), normalized by the image size.
        """
        src_boxes = _matched_boxes(layers, matches)
        loss_bbox = F.l1_loss(src_boxes, matches.boxes, reduction="none")
        loss_giou = 1 - generalized_box_iou_aligned(
            box_cxcywh_to_xyxy(src_boxes), box_cxcywh_to_xyxy(matches.boxes)
        )
        boxes_weight = self._get_boxes_weight(layers, matches)
        if boxes_weight is not None:
            loss_giou = loss_giou * boxes_weight
        return {
            "loss_bbox": matches.sum_per_layer(loss_bbox) / num_boxes,
            "loss_giou": matches.sum_per_layer(loss_giou) / num_boxes,
        }

    def loss_fgl(self, layers, matches, num_boxes, up, reg_scale):
        """Compute Fine-Grained Localization (FGL) Loss."""
        idx = (matches.batch_idx, matches.src_idx)
        pred_corners = _stack(layers, "pred_corners")[idx]
        with torch.no_grad():
            target_corners, weight_right, weight_left = bbox2distance(
                _stack(layers, "ref_points")[idx],
                box_cxcywh_to_xyxy(matches.boxes),
                self.reg_max,
                reg_scale,
                up,
            )
        loss = self.unimodal_distribution_focal_loss(
            pred_corners.reshape(-1, self.reg_max + 1),
            target_corners,
            weight_right,
            weight_left,
            _matched_iou(layers, matches).repeat_interleave(4),
            reduction="none",
        )
        return {"loss_fgl": matches.sum_per_layer(loss) / num_boxes}

    def loss_ddf(self, layers, matches, pos_neg_weights, T=5):
        """Compute Decoupled Distillation Focal (DDF) Loss.

        Args:
            pos_neg_weights: Weights of the matched and the unmatched predictions.
        """
        num_layers = len(layers)
        # Shape (num_layers, B, num_queries, 4, reg_max + 1)
        pred_corners = torch.stack([o["pred_corners"] for o in layers])
        pred_corners = pred_corners.unflatten(-1, (4, self.reg_max + 1))
        # The first dimension is 1 if all layers have the same teacher.
        teacher_corners = _stack_teacher(layers, "teacher_corners")
        teacher_corners = teacher_corners.unflatten(-1, (4, self.reg_max + 1))

        # Shape (num_layers * B, num_queries)
        idx = (matches.batch_idx, matches.src_idx)
        weight = _stack_teacher(layers, "teacher_logits").sigmoid().max(dim=-1)[0]
        weight = weight.expand(num_layers, -1, -1).flatten(0, 1).clone()
        weight[idx] = _matched_iou(layers, matches).to(weight.dtype)
        mask = torch.zeros_like(weight, dtype=torch.bool)
        mask[idx] = True

        loss = F.kl_div(
            F.log_softmax(pred_corners / T, dim=-1),
            F.softmax(teacher_corners / T, dim=-1).expand_as(pred_corners),
            reduction="none",
        )
        # The four edges of a box have the same weight.
        loss = weight * (T**2) * loss.sum((-1, -2)).flatten(0, 1)

        # Mean over the edges of the matched and of the unmatched predictions.
        num_matched = 4 * matches.num_per_layer
        num_unmatched = 4 * mask.numel() // num_layers - num_matched
        loss_pos = _sum_per_layer(loss * mask, num_layers) / max(num_matched, 1)
        loss_neg = _sum_per_layer(loss * ~mask, num_layers) / max(num_unmatched, 1)
        weight_pos, weight_neg = pos_neg_weights
        loss = (loss_pos * weight_pos + loss_neg * weight_neg) / (
            weight_pos + weight_neg
        )

        # The last denoising layer is its own teacher and has no loss.
        is_teacher = (pred_corners == teacher_corners).flatten(1).all(dim=1)
        return {"loss_ddf": torch.where(is_teacher, 0.0, loss)}

    def _get_src_permutation_idx(self, indices):
        # permute predictions following indices
        batch_idx = torch.cat(
            [torch.full_like(src, i) for i, (src, _) in enumerate(indices)]
        )
        src_idx = torch.cat([src for (src, _) in indices])
        return batch_idx, src_idx

    def _get_tgt_permutation_idx(self, indices):
        # permute targets following indices
        batch_idx = torch.cat(
            [torch.full_like(tgt, i) for i, (_, tgt) in enumerate(indices)]
        )
        tgt_idx = torch.cat([tgt for (_, tgt) in indices])
        return batch_idx, tgt_idx

    def _get_go_indices(self, indices, indices_aux_list):
        """Get a matching union set across all decoder layers.

        Returns one (query, target) index pair per image. Every query appears at most
        once, with the target that it is matched to in most layers.
        """
        results = []
        for matches in zip(indices, *indices_aux_list):
            src = torch.cat([src for src, _ in matches])
            tgt = torch.cat([tgt for _, tgt in matches])
            # Encode every (query, target) pair as a single integer. torch.unique is much
            # faster for integers than for rows. The order is the same because
            # num_targets is larger than every target index.
            num_targets = int(tgt.max()) + 1 if len(tgt) > 0 else 1
            unique, counts = torch.unique(src * num_targets + tgt, return_counts=True)
            # Keep the most frequent target of every query. torch.argsort is not stable
            # and decides ties, so another sort changes the matches.
            unique_sorted = unique[torch.argsort(counts, descending=True)]
            src_to_tgt: dict[int, int] = {}
            for pair in unique_sorted.tolist():
                src_idx, tgt_idx = divmod(pair, num_targets)
                src_to_tgt.setdefault(src_idx, tgt_idx)
            final_src = torch.tensor(
                list(src_to_tgt.keys()), dtype=torch.int64, device=src.device
            )
            final_tgt = torch.tensor(
                list(src_to_tgt.values()), dtype=torch.int64, device=src.device
            )
            results.append((final_src, final_tgt))
        return results

    def get_layer_loss(self, loss, outputs, targets, indices, num_boxes):
        """Computes a loss that cannot be computed for all layers at once.

        Override this method in a subclass to add a loss.

        Args:
            outputs: Outputs of a single layer.
            indices: Matches of the layer, one (prediction, target) tuple per image.
        """
        raise ValueError(
            f"Unknown loss '{loss}'. Available losses are vfl, focal, boxes and local."
        )

    def forward(self, outputs, targets, world_size, **kwargs):
        """This performs the loss computation.
        Parameters:
             outputs: dict of tensors, see the output specification of the model for the format
             targets: list of dicts, such that len(targets) == batch_size.
                      The expected keys in each dict depends on the losses applied, see each loss' doc
        """
        device = outputs["pred_logits"].device
        if outputs["pred_logits"].shape[-1] != self.num_classes:
            raise ValueError(
                f"Expected logits with {self.num_classes} classes, but got "
                f"{outputs['pred_logits'].shape[-1]}."
            )

        # The outputs of all layers that predict the same queries, by loss name suffix.
        layers = {"": {k: v for k, v in outputs.items() if "aux" not in k}}
        enc_layers = {}
        if "aux_outputs" in outputs:
            for i, aux_outputs in enumerate(outputs["aux_outputs"]):
                layers[f"_aux_{i}"] = aux_outputs
            layers["_pre"] = outputs["pre_outputs"]
            for i, aux_outputs in enumerate(outputs["enc_aux_outputs"]):
                enc_layers[f"_enc_{i}"] = aux_outputs

        # Match every layer separately.
        indices = {
            suffix: self.matcher(layer, targets)["indices"]
            for suffix, layer in {**layers, **enc_layers}.items()
        }
        # Compute the average number of target boxes accross all nodes, for normalization purposes
        num_boxes = _mean_across_devices(
            sum(len(t["labels"]) for t in targets), world_size, device
        )

        # The box losses use the matching union set across all decoder layers.
        if "aux_outputs" in outputs:
            first, *others = indices.values()
            indices_go = self._get_go_indices(first, others)
            num_boxes_go = _mean_across_devices(
                sum(len(src) for src, _ in indices_go), world_size, device
            )
        else:
            indices_go = indices[""]
            num_boxes_go = num_boxes

        # The DDF loss weights the mean loss of the matched and of the unmatched
        # predictions by the square root of their number. The denoising queries use the
        # same weights.
        num_edges = 4 * outputs["pred_logits"].shape[:2].numel()
        num_edges_pos = 4 * sum(len(src) for src, _ in indices_go)
        loss_kwargs = {
            "up": outputs.get("up"),
            "reg_scale": outputs.get("reg_scale"),
            "pos_neg_weights": (
                num_edges_pos**0.5,
                (num_edges - num_edges_pos) ** 0.5,
            ),
        }

        losses = self._get_losses(
            layers=layers,
            targets=targets,
            indices=indices,
            indices_go=indices_go,
            num_boxes=num_boxes,
            num_boxes_go=num_boxes_go,
            **loss_kwargs,
        )

        # In case of encoder auxiliary losses.
        if enc_layers:
            enc_targets = targets
            if outputs["enc_meta"]["class_agnostic"]:
                enc_targets = [
                    {**t, "labels": torch.zeros_like(t["labels"])} for t in targets
                ]
            losses.update(
                self._get_losses(
                    layers=enc_layers,
                    targets=enc_targets,
                    indices=indices,
                    indices_go=indices_go,
                    num_boxes=num_boxes,
                    num_boxes_go=num_boxes_go,
                    **loss_kwargs,
                )
            )

        # In case of cdn auxiliary losses. For dfine
        if "dn_outputs" in outputs:
            dn_layers = {f"_dn_{i}": o for i, o in enumerate(outputs["dn_outputs"])}
            if "dn_pre_outputs" in outputs:
                dn_layers["_dn_pre"] = outputs["dn_pre_outputs"]
            indices_dn = self.get_cdn_matched_indices(outputs["dn_meta"], targets)
            dn_num_boxes = max(num_boxes * outputs["dn_meta"]["dn_num_group"], 1)
            losses.update(
                self._get_losses(
                    layers=dn_layers,
                    targets=targets,
                    indices=dict.fromkeys(dn_layers, indices_dn),
                    indices_go=indices_dn,
                    num_boxes=dn_num_boxes,
                    num_boxes_go=dn_num_boxes,
                    **loss_kwargs,
                )
            )

        return losses

    def _get_losses(
        self,
        layers: dict[str, dict[str, Tensor]],
        targets: list[dict[str, Tensor]],
        indices: dict[str, list[tuple[Tensor, Tensor]]],
        indices_go: list[tuple[Tensor, Tensor]],
        num_boxes: float,
        num_boxes_go: float,
        up: Tensor | None,
        reg_scale: Tensor | None,
        pos_neg_weights: tuple[float, float],
    ) -> dict[str, Tensor]:
        """Computes the weighted losses of layers that predict the same queries.

        Args:
            layers: Outputs of every layer, by the suffix of the loss names.
            indices: Matches of every layer for the classification losses.
            indices_go: Matches of all layers for the box losses.
        """
        box_matches = _Matches.from_indices(indices_go * len(layers), targets)
        if all(indices[suffix] is indices_go for suffix in layers):
            cls_matches = box_matches
        else:
            cls_matches = _Matches.from_indices(
                [match for suffix in layers for match in indices[suffix]], targets
            )
        losses: dict[str, Tensor] = {}

        def add(suffixes: list[str], layer_losses: dict[str, Tensor]) -> None:
            for name, values in layer_losses.items():
                if name in self.weight_dict:
                    # NaNs are ignored. For debugging Objects365 pre-train.
                    values = torch.nan_to_num(values * self.weight_dict[name], nan=0.0)
                    losses.update(
                        {name + s: v for s, v in zip(suffixes, values.unbind())}
                    )

        suffixes, outputs = list(layers), list(layers.values())
        for loss in self.losses:
            if loss == "vfl":
                add(suffixes, self.loss_labels_vfl(outputs, cls_matches, num_boxes))
            elif loss == "focal":
                add(suffixes, self.loss_labels_focal(outputs, cls_matches, num_boxes))
            elif loss == "boxes":
                add(suffixes, self.loss_boxes(outputs, box_matches, num_boxes_go))
            elif loss == "local":
                fgl_suffixes = [s for s in layers if "pred_corners" in layers[s]]
                if fgl_suffixes:
                    add(
                        fgl_suffixes,
                        self.loss_fgl(
                            [layers[s] for s in fgl_suffixes],
                            box_matches.for_layers(len(fgl_suffixes)),
                            num_boxes_go,
                            up=up,
                            reg_scale=reg_scale,
                        ),
                    )
                ddf_suffixes = [s for s in layers if "teacher_corners" in layers[s]]
                if ddf_suffixes:
                    add(
                        ddf_suffixes,
                        self.loss_ddf(
                            [layers[s] for s in ddf_suffixes],
                            box_matches.for_layers(len(ddf_suffixes)),
                            pos_neg_weights=pos_neg_weights,
                        ),
                    )
            else:
                for suffix, layer in layers.items():
                    layer_losses = self.get_layer_loss(
                        loss, layer, targets, indices[suffix], num_boxes
                    )
                    add([suffix], {k: v[None] for k, v in layer_losses.items()})
        return losses

    def _get_boxes_weight(self, layers, matches):
        if self.boxes_weight_format is None:
            return None
        if self.boxes_weight_format == "iou":
            return _matched_iou(layers, matches)
        if self.boxes_weight_format == "giou":
            return generalized_box_iou_aligned(
                box_cxcywh_to_xyxy(_matched_boxes(layers, matches).detach()),
                box_cxcywh_to_xyxy(matches.boxes),
            )
        raise AttributeError()

    @staticmethod
    def get_cdn_matched_indices(dn_meta, targets):
        """get_cdn_matched_indices"""
        dn_positive_idx, dn_num_group = (
            dn_meta["dn_positive_idx"],
            dn_meta["dn_num_group"],
        )
        num_gts = [len(t["labels"]) for t in targets]
        device = targets[0]["labels"].device

        dn_match_indices = []
        for i, num_gt in enumerate(num_gts):
            if num_gt > 0:
                gt_idx = torch.arange(num_gt, dtype=torch.int64, device=device)
                gt_idx = gt_idx.tile(dn_num_group)
                assert len(dn_positive_idx[i]) == len(gt_idx)
                dn_match_indices.append((dn_positive_idx[i], gt_idx))
            else:
                dn_match_indices.append(
                    (
                        torch.zeros(0, dtype=torch.int64, device=device),
                        torch.zeros(0, dtype=torch.int64, device=device),
                    )
                )

        return dn_match_indices

    def feature_loss_function(self, fea, target_fea):
        loss = (fea - target_fea) ** 2 * ((fea > 0) | (target_fea > 0)).float()
        return torch.abs(loss)

    def unimodal_distribution_focal_loss(
        self,
        pred,
        label,
        weight_right,
        weight_left,
        weight=None,
        reduction="sum",
        avg_factor=None,
    ):
        dis_left = label.long()
        dis_right = dis_left + 1

        loss = F.cross_entropy(pred, dis_left, reduction="none") * weight_left.reshape(
            -1
        ) + F.cross_entropy(pred, dis_right, reduction="none") * weight_right.reshape(
            -1
        )

        if weight is not None:
            weight = weight.float()
            loss = loss * weight

        if avg_factor is not None:
            loss = loss.sum() / avg_factor
        elif reduction == "mean":
            loss = loss.mean()
        elif reduction == "sum":
            loss = loss.sum()

        return loss

    def get_gradual_steps(self, outputs):
        num_layers = len(outputs["aux_outputs"]) + 1 if "aux_outputs" in outputs else 1
        step = 0.5 / (num_layers - 1)
        opt_list = (
            [0.5 + step * i for i in range(num_layers)] if num_layers > 1 else [1]
        )
        return opt_list


@dataclass
class _Matches:
    """Matched predictions and targets of all images in all layers.

    The layers are stacked along the batch dimension. All tensors have one entry per
    match, ordered by layer and image.

    Attributes:
        batch_idx: Index of the image in the stacked batch, ``layer * B + image``.
        src_idx: Index of the query.
        labels: Target class ids.
        boxes: Target boxes of shape ``(num_matches, 4)`` in ``cxcywh`` format.
        layer_sizes: Number of matches of every layer.
    """

    batch_idx: Tensor
    src_idx: Tensor
    labels: Tensor
    boxes: Tensor
    layer_sizes: list[int]

    @classmethod
    def from_indices(
        cls, indices: list[tuple[Tensor, Tensor]], targets: list[dict[str, Tensor]]
    ) -> _Matches:
        """Creates the matches from one (prediction, target) tuple per layer and image."""
        num_layers = len(indices) // len(targets)
        device = targets[0]["labels"].device
        labels = torch.cat([t["labels"] for t in targets]).long()
        boxes = torch.cat([t["boxes"] for t in targets])

        # Every image starts at an offset in the concatenated targets.
        sizes = torch.tensor([0] + [len(t["labels"]) for t in targets[:-1]])
        offsets = sizes.cumsum(0).repeat(num_layers)
        image_idx = torch.stack([torch.arange(len(indices)), offsets])
        num_matches = [len(src) for src, _ in indices]
        image_idx = image_idx.repeat_interleave(torch.tensor(num_matches), dim=1)

        # Move everything at once, because the matcher returns the indices on the CPU.
        src_tgt = torch.stack(
            [
                torch.cat([src for src, _ in indices]),
                torch.cat([tgt for _, tgt in indices]),
            ]
        )
        batch_idx, offset = image_idx.to(device)
        src_idx, tgt_idx = src_tgt.to(device)
        tgt_idx = tgt_idx + offset
        return cls(
            batch_idx=batch_idx,
            src_idx=src_idx,
            labels=labels[tgt_idx],
            boxes=boxes[tgt_idx],
            layer_sizes=[
                sum(num_matches[i : i + len(targets)])
                for i in range(0, len(indices), len(targets))
            ],
        )

    @property
    def num_per_layer(self) -> int:
        """Number of matches per layer. Fails if the layers have different numbers."""
        if len(set(self.layer_sizes)) != 1:
            raise ValueError(
                "All layers must have the same number of matches, but got "
                f"{self.layer_sizes}."
            )
        return self.layer_sizes[0]

    def sum_per_layer(self, loss: Tensor) -> Tensor:
        """Sums a loss with the same number of values for every match."""
        values_per_match = loss.numel() // max(len(self.src_idx), 1)
        num_values = self.num_per_layer * values_per_match
        return loss.reshape(len(self.layer_sizes), num_values).sum(dim=1)

    def for_layers(self, num_layers: int) -> _Matches:
        """Returns the matches for fewer layers. All layers must have the same matches."""
        end = num_layers * self.num_per_layer
        return _Matches(
            batch_idx=self.batch_idx[:end],
            src_idx=self.src_idx[:end],
            labels=self.labels[:end],
            boxes=self.boxes[:end],
            layer_sizes=self.layer_sizes[:num_layers],
        )


def _stack(layers: list[dict[str, Tensor]], name: str) -> Tensor:
    """Stacks the outputs of all layers along the batch dimension."""
    return torch.cat([layer[name] for layer in layers])


def _stack_teacher(layers: list[dict[str, Tensor]], name: str) -> Tensor:
    """Returns the teacher outputs with shape ``(num_layers or 1, B, ...)``.

    The first dimension is 1 if all layers have the same teacher, which saves memory.
    """
    if all(layer[name] is layers[0][name] for layer in layers):
        return layers[0][name].detach()[None]
    return torch.stack([layer[name].detach() for layer in layers])


def _matched_boxes(layers: list[dict[str, Tensor]], matches: _Matches) -> Tensor:
    boxes = _stack(layers, "pred_boxes")[matches.batch_idx, matches.src_idx]
    return sanitize_boxes_cxcywh_normalized(boxes)


def _matched_iou(layers: list[dict[str, Tensor]], matches: _Matches) -> Tensor:
    return box_iou_aligned(
        box_cxcywh_to_xyxy(_matched_boxes(layers, matches).detach()),
        box_cxcywh_to_xyxy(matches.boxes),
    )


def _sum_per_layer(loss: Tensor, num_layers: int) -> Tensor:
    """Sums a loss with the same number of elements for every layer."""
    return loss.reshape(num_layers, loss.numel() // num_layers).sum(dim=1)


def _mean_across_devices(value: int, world_size: int, device: torch.device) -> float:
    """Returns the mean value across all devices, but at least 1."""
    if not is_dist_available_and_initialized():
        return max(value / world_size, 1.0)
    total = torch.as_tensor([value], dtype=torch.float, device=device)
    torch.distributed.all_reduce(total)
    return torch.clamp(total / world_size, min=1).item()
