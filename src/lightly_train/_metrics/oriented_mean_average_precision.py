#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

import contextlib
import io
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor
from torchmetrics import Metric
from torchmetrics.utilities.data import dim_zero_cat

from lightly_train._metrics.metric_args import MetricArgs
from lightly_train._metrics.oriented_box_iou import oriented_box_iou


class OrientedMeanAveragePrecisionArgs(MetricArgs):
    # Aerial images can contain more than the 100 instances that COCO evaluates.
    max_detections: int = 300

    def get_torchmetrics_instances(
        self,
        *,
        classwise: bool,
        prefix: str,
        class_names: Sequence[str],
    ) -> dict[str, Metric]:
        return {
            "map": OrientedMeanAveragePrecision(
                prefix=prefix,
                class_names=class_names,
                max_detections=self.max_detections,
                class_metrics=classwise,
            )
        }

    def supports_classwise(self) -> bool:
        return True

    def get_metric_names(self) -> list[str]:
        return ["map", "map_50", "map_75", "map_50_voc07", "mar"]


class OrientedMeanAveragePrecision(Metric):
    """COCO mean average precision, based on the exact IoU of oriented boxes.

    ``map_50_voc07`` averages the precision over 11 recall thresholds as in the DOTA
    benchmark. Instances are matched as in COCO.

    Values are -1 if there are no targets, as in COCO.
    """

    is_differentiable = False
    higher_is_better = True
    full_state_update = False

    # Predictions and targets of all images are concatenated. The counts are the number
    # of instances per image.
    pred_counts: list[Tensor]
    pred_labels: list[Tensor]
    pred_scores: list[Tensor]
    pred_boxes: list[Tensor]
    target_counts: list[Tensor]
    target_labels: list[Tensor]
    target_boxes: list[Tensor]

    def __init__(
        self,
        *,
        prefix: str,
        class_names: Sequence[str],
        max_detections: int = 300,
        class_metrics: bool = False,
        **kwargs: Any,
    ) -> None:
        """Create the metric.

        Args:
            prefix: Prefix of the metric names.
            class_names: Names of the internal classes.
            max_detections: Number of highest scoring instances per image and class.
            class_metrics: If True, also returns the metric per class.
        """
        super().__init__(**kwargs)
        self.prefix = prefix
        self.class_names = class_names
        self.max_detections = max_detections
        self.class_metrics = class_metrics
        for name in [
            "pred_counts",
            "pred_labels",
            "pred_scores",
            "pred_boxes",
            "target_counts",
            "target_labels",
            "target_boxes",
        ]:
            self.add_state(name, default=[], dist_reduce_fx="cat")

    def update(
        self,
        preds: Sequence[Mapping[str, Tensor]],
        target: Sequence[Mapping[str, Tensor]],
    ) -> None:
        """Add images.

        Boxes are (cx, cy, w, h, angle) in pixels. Angle is in radians, clockwise in the
        image.

        Args:
            preds:
                One dictionary per image with ``"labels"`` of shape ``(N,)``,
                ``"scores"`` of shape ``(N,)``, and ``"boxes"`` of shape ``(N, 5)``.
            target:
                One dictionary per image with ``"labels"`` of shape ``(T,)`` and
                ``"boxes"`` of shape ``(T, 5)``.
        """
        for image_preds, image_target in zip(preds, target):
            self.pred_counts.append(_get_count(image_preds["labels"]))
            self.pred_labels.append(image_preds["labels"])
            self.pred_scores.append(image_preds["scores"])
            self.pred_boxes.append(image_preds["boxes"])
            self.target_counts.append(_get_count(image_target["labels"]))
            self.target_labels.append(image_target["labels"])
            self.target_boxes.append(image_target["boxes"])

    def compute(self) -> dict[str, Tensor]:
        precision, recall, thresholds = self._evaluate()
        is_50, is_75 = np.isclose(thresholds, 0.5), np.isclose(thresholds, 0.75)
        values = {
            "map": precision,
            "map_50": precision[is_50],
            "map_75": precision[is_75],
            # Every 10th of the 101 recall thresholds of COCO.
            "map_50_voc07": precision[is_50][:, ::10],
            "mar": recall,
        }
        result = {
            f"{self.prefix}/{name}": _get_mean(value) for name, value in values.items()
        }
        if self.class_metrics:
            for i, class_name in enumerate(self.class_names):
                result[f"{self.prefix}_classwise/map_{class_name}"] = _get_mean(
                    precision[:, :, i]
                )
        return result

    def _evaluate(
        self,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Returns (precision, recall, iou_thresholds).

        Precision has shape (iou_thresholds, recall_thresholds, classes) and recall has
        shape (iou_thresholds, classes).
        """
        if len(self.target_counts) == 0:
            thresholds = np.linspace(0.5, 0.95, 10)
            shape = (len(thresholds), 101, len(self.class_names))
            return np.full(shape, -1.0), np.full(shape[::2], -1.0), thresholds

        # Imported here because it is an optional dependency of torchmetrics.
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval

        class OrientedCOCOeval(COCOeval):  # type: ignore[misc]
            # Instances per (image_id, category_id). Set by COCOeval.
            _gts: dict[tuple[int, int], list[dict[str, Any]]]
            _dts: dict[tuple[int, int], list[dict[str, Any]]]

            def computeIoU(self, imgId: int, catId: int) -> Any:
                targets, preds = self._gts[imgId, catId], self._dts[imgId, catId]
                if not targets or not preds:
                    return []
                # COCO expects the predictions sorted by score.
                order = np.argsort([-pred["score"] for pred in preds], kind="mergesort")
                order = order[: self.params.maxDets[-1]]
                return oriented_box_iou(
                    torch.tensor(
                        [preds[i]["bbox"] for i in order], dtype=torch.float64
                    ),
                    torch.tensor([t["bbox"] for t in targets], dtype=torch.float64),
                ).numpy()

            def evaluateImg(  # type: ignore[override]
                self, imgId: int, catId: int, aRng: Any, maxDet: int
            ) -> dict[str, Any] | None:
                # Faster than the parent, which loops over all thresholds and pairs.
                targets, preds = self._gts[imgId, catId], self._dts[imgId, catId]
                if not targets and not preds:
                    return None
                scores = np.sort([-pred["score"] for pred in preds])[:maxDet] * -1
                ious = np.asarray(self.ious[imgId, catId], dtype=np.float64)
                matches = _match(
                    ious=ious.reshape(len(scores), len(targets)),
                    thresholds=self.params.iouThrs,
                )
                return {
                    "dtScores": scores.tolist(),
                    "dtMatches": matches,
                    "dtIgnore": np.zeros_like(matches),
                    "gtIgnore": np.zeros(len(targets), dtype=np.bool_),
                }

        num_images = len(_to_numpy(self.target_counts))
        images = [{"id": i} for i in range(num_images)]
        categories = [{"id": i} for i in range(len(self.class_names))]
        pred_annotations = _get_annotations(
            counts=self.pred_counts, labels=self.pred_labels, boxes=self.pred_boxes
        )
        for annotation, score in zip(
            pred_annotations, _to_numpy(self.pred_scores).tolist()
        ):
            annotation["score"] = score
        target_annotations = _get_annotations(
            counts=self.target_counts,
            labels=self.target_labels,
            boxes=self.target_boxes,
        )
        coco_target, coco_preds = COCO(), COCO()
        for coco, coco_annotations in [
            (coco_target, target_annotations),
            (coco_preds, pred_annotations),
        ]:
            dataset: Any = {
                "images": images,
                "categories": categories,
                "annotations": coco_annotations,
            }
            coco.dataset = dataset
        # COCO prints to stdout.
        with contextlib.redirect_stdout(io.StringIO()):
            coco_target.createIndex()
            coco_preds.createIndex()
            coco_eval = OrientedCOCOeval(coco_target, coco_preds, iouType="bbox")
            coco_eval.params.maxDets = [self.max_detections]
            coco_eval.params.areaRng = [[0, float("inf")]]
            coco_eval.params.areaRngLbl = ["all"]
            coco_eval.evaluate()
            coco_eval.accumulate()
        return (
            coco_eval.eval["precision"][..., 0, 0],
            coco_eval.eval["recall"][..., 0, 0],
            coco_eval.params.iouThrs,
        )


def _match(
    ious: NDArray[np.float64], thresholds: NDArray[np.float64]
) -> NDArray[np.bool_]:
    """Matches every prediction to the best target that is still available.

    Args:
        ious: Array with shape (n_preds, n_targets). Predictions are sorted by score.
        thresholds: Minimum IoUs of a match.

    Returns:
        Mask of the matched predictions with shape (n_thresholds, n_preds).
    """
    num_preds, num_targets = ious.shape
    matches = np.zeros((len(thresholds), num_preds), dtype=np.bool_)
    if num_targets == 0:
        return matches
    # COCO tolerates rounding errors for a threshold of 1.
    thresholds = np.minimum(thresholds, 1 - 1e-10)
    is_available = np.ones((len(thresholds), num_targets), dtype=np.bool_)
    for i in np.flatnonzero(ious.max(axis=1) >= thresholds.min()):
        available_ious = np.where(is_available, ious[i], -1.0)
        # COCO prefers the last target if multiple targets have the same IoU.
        best = num_targets - 1 - available_ious[:, ::-1].argmax(axis=1)
        best_ious = available_ious[np.arange(len(thresholds)), best]
        matches[:, i] = best_ious >= thresholds
        rows = np.flatnonzero(matches[:, i])
        is_available[rows, best[rows]] = False
    return matches


def _get_count(labels: Tensor) -> Tensor:
    return torch.tensor([len(labels)], device=labels.device)


def _to_numpy(state: list[Tensor] | Tensor) -> NDArray[Any]:
    # The state is already concatenated after a synchronization across devices.
    array: Tensor = dim_zero_cat(state).detach()
    if array.is_floating_point():
        array = array.cpu().double()
    result: NDArray[Any] = array.cpu().numpy()
    return result


def _get_annotations(
    *,
    counts: list[Tensor],
    labels: list[Tensor],
    boxes: list[Tensor],
) -> list[dict[str, Any]]:
    counts_array = _to_numpy(counts)
    image_ids = np.repeat(np.arange(len(counts_array)), counts_array).tolist()
    boxes_array = _to_numpy(boxes)
    areas = (boxes_array[:, 2] * boxes_array[:, 3]).tolist()
    return [
        {
            # COCO uses 0 for unmatched instances.
            "id": i + 1,
            "image_id": image_id,
            "category_id": label,
            "bbox": box,
            "area": area,
            "iscrowd": 0,
        }
        for i, (image_id, label, box, area) in enumerate(
            zip(image_ids, _to_numpy(labels).tolist(), boxes_array.tolist(), areas)
        )
    ]


def _get_mean(values: NDArray[np.float64]) -> Tensor:
    """Mean of the values without -1, which marks classes without targets."""
    values = values[values > -1]
    return torch.tensor(values.mean() if values.size else -1.0, dtype=torch.float32)
