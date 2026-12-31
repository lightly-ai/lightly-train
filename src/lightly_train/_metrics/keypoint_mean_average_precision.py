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

# COCO evaluates the 20 highest scoring instances per image.
_MAX_DETECTIONS = 20


class KeypointMeanAveragePrecisionArgs(MetricArgs):
    def get_torchmetrics_instances(
        self,
        *,
        classwise: bool,
        prefix: str,
        class_names: Sequence[str],
        oks_sigmas: Sequence[float],
    ) -> dict[str, Metric]:
        return {
            "map": KeypointMeanAveragePrecision(
                prefix=prefix,
                class_names=class_names,
                oks_sigmas=oks_sigmas,
                class_metrics=classwise,
            )
        }

    def supports_classwise(self) -> bool:
        return True

    def get_metric_names(self) -> list[str]:
        return [
            "map",
            "map_50",
            "map_75",
            "map_medium",
            "map_large",
            "mar",
            "mar_medium",
            "mar_large",
        ]


class KeypointMeanAveragePrecision(Metric):
    """COCO keypoint mean average precision, based on object keypoint similarity (OKS).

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
    pred_keypoints: list[Tensor]
    target_counts: list[Tensor]
    target_labels: list[Tensor]
    target_boxes: list[Tensor]
    target_areas: list[Tensor]
    target_keypoints: list[Tensor]
    target_visibility: list[Tensor]

    def __init__(
        self,
        *,
        prefix: str,
        class_names: Sequence[str],
        oks_sigmas: Sequence[float],
        class_metrics: bool = False,
        **kwargs: Any,
    ) -> None:
        """Create the metric.

        Args:
            prefix: Prefix of the metric names.
            class_names: Names of the internal classes.
            oks_sigmas: Tolerance per keypoint.
            class_metrics: If True, also returns the metric per class.
        """
        super().__init__(**kwargs)
        self.prefix = prefix
        self.class_names = class_names
        self.oks_sigmas = oks_sigmas
        self.class_metrics = class_metrics
        for name in [
            "pred_counts",
            "pred_labels",
            "pred_scores",
            "pred_keypoints",
            "target_counts",
            "target_labels",
            "target_boxes",
            "target_areas",
            "target_keypoints",
            "target_visibility",
        ]:
            self.add_state(name, default=[], dist_reduce_fx="cat")

    def update(
        self,
        preds: Sequence[Mapping[str, Tensor]],
        target: Sequence[Mapping[str, Tensor]],
    ) -> None:
        """Add images.

        Coordinates are in pixels of the original images.

        Args:
            preds:
                One dictionary per image with ``"labels"`` of shape ``(N,)``,
                ``"scores"`` of shape ``(N,)``, and ``"keypoints"`` of shape
                ``(N, num_keypoints, 2)``.
            target:
                One dictionary per image with ``"labels"`` of shape ``(T,)``,
                ``"boxes"`` with ``cxcywh`` boxes of shape ``(T, 4)``, ``"areas"`` of
                shape ``(T,)``, ``"keypoints"`` of shape ``(T, num_keypoints, 2)``, and
                ``"keypoint_visibility"`` of shape ``(T, num_keypoints)``.
        """
        for image_preds, image_target in zip(preds, target):
            self.pred_counts.append(_get_count(image_preds["labels"]))
            self.pred_labels.append(image_preds["labels"])
            self.pred_scores.append(image_preds["scores"])
            self.pred_keypoints.append(image_preds["keypoints"])
            self.target_counts.append(_get_count(image_target["labels"]))
            self.target_labels.append(image_target["labels"])
            self.target_boxes.append(image_target["boxes"])
            self.target_areas.append(image_target["areas"])
            self.target_keypoints.append(image_target["keypoints"])
            self.target_visibility.append(image_target["keypoint_visibility"])

    def compute(self) -> dict[str, Tensor]:
        # Imported here because it is an optional dependency of torchmetrics.
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval

        images = [{"id": i} for i in range(len(_to_numpy(self.target_counts)))]
        categories = [{"id": i} for i in range(len(self.class_names))]
        coco_target, coco_preds = COCO(), COCO()
        for coco, coco_annotations in [
            (coco_target, self._get_target_annotations()),
            (coco_preds, self._get_pred_annotations()),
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
            coco_eval = COCOeval(coco_target, coco_preds, iouType="keypoints")
            coco_eval.params.kpt_oks_sigmas = np.array(self.oks_sigmas)
            coco_eval.params.maxDets = [_MAX_DETECTIONS]
            coco_eval.evaluate()
            coco_eval.accumulate()

        # (thresholds, recalls, classes, areas) and (thresholds, classes, areas).
        precision = coco_eval.eval["precision"][..., 0]
        recall = coco_eval.eval["recall"][..., 0]
        thresholds = coco_eval.params.iouThrs
        areas = {name: i for i, name in enumerate(coco_eval.params.areaRngLbl)}
        values = {
            "map": precision[..., areas["all"]],
            "map_50": precision[np.isclose(thresholds, 0.5)][..., areas["all"]],
            "map_75": precision[np.isclose(thresholds, 0.75)][..., areas["all"]],
            "map_medium": precision[..., areas["medium"]],
            "map_large": precision[..., areas["large"]],
            "mar": recall[..., areas["all"]],
            "mar_medium": recall[..., areas["medium"]],
            "mar_large": recall[..., areas["large"]],
        }
        result = {
            f"{self.prefix}/{name}": _get_mean(value) for name, value in values.items()
        }
        if self.class_metrics:
            for i, class_name in enumerate(self.class_names):
                result[f"{self.prefix}_classwise/map_{class_name}"] = _get_mean(
                    precision[:, :, i, areas["all"]]
                )
        return result

    def _get_target_annotations(self) -> list[dict[str, Any]]:
        keypoints = _to_numpy(self.target_keypoints)
        visibility = _to_numpy(self.target_visibility)
        boxes = _to_numpy(self.target_boxes)
        # COCO boxes are (x_min, y_min, width, height).
        boxes = np.concatenate([boxes[:, :2] - boxes[:, 2:] / 2, boxes[:, 2:]], axis=1)
        return [
            {
                "id": i + 1,
                "image_id": image_id,
                "category_id": label,
                "bbox": box,
                "area": area,
                "iscrowd": 0,
                "keypoints": instance_keypoints,
                "num_keypoints": num_keypoints,
            }
            for i, (
                image_id,
                label,
                box,
                area,
                instance_keypoints,
                num_keypoints,
            ) in enumerate(
                zip(
                    _get_image_ids(self.target_counts),
                    _to_numpy(self.target_labels).tolist(),
                    boxes.tolist(),
                    _to_numpy(self.target_areas).tolist(),
                    _to_coco_keypoints(keypoints, visibility),
                    (visibility > 0).sum(axis=1).tolist(),
                )
            )
        ]

    def _get_pred_annotations(self) -> list[dict[str, Any]]:
        keypoints = _to_numpy(self.pred_keypoints)
        # COCO derives the area of predictions from the extent of the keypoints.
        sizes = keypoints.max(axis=1) - keypoints.min(axis=1)
        return [
            {
                "id": i + 1,
                "image_id": image_id,
                "category_id": label,
                "score": score,
                "area": area,
                "keypoints": instance_keypoints,
            }
            for i, (image_id, label, score, area, instance_keypoints) in enumerate(
                zip(
                    _get_image_ids(self.pred_counts),
                    _to_numpy(self.pred_labels).tolist(),
                    _to_numpy(self.pred_scores).tolist(),
                    (sizes[:, 0] * sizes[:, 1]).tolist(),
                    _to_coco_keypoints(keypoints, np.ones(keypoints.shape[:2])),
                )
            )
        ]


def _get_count(labels: Tensor) -> Tensor:
    return torch.tensor([len(labels)], device=labels.device)


def _to_numpy(state: list[Tensor] | Tensor) -> NDArray[Any]:
    # The state is already concatenated after a synchronization across devices.
    array: Tensor = dim_zero_cat(state)
    if array.is_floating_point():
        array = array.double() if array.device.type != "mps" else array.float()
    result: NDArray[Any] = array.cpu().numpy()
    return result


def _get_image_ids(counts: list[Tensor]) -> list[int]:
    counts_array = _to_numpy(counts)
    image_ids: list[int] = np.repeat(
        np.arange(len(counts_array)), counts_array
    ).tolist()
    return image_ids


def _to_coco_keypoints(
    keypoints: NDArray[Any], visibility: NDArray[Any]
) -> list[list[float]]:
    """Returns ``[x_0, y_0, visibility_0, x_1, ...]`` per instance."""
    coco_keypoints: list[list[float]] = (
        np.concatenate([keypoints, visibility[..., None]], axis=-1)
        .reshape(len(keypoints), keypoints.shape[1] * 3)
        .tolist()
    )
    return coco_keypoints


def _get_mean(values: NDArray[np.float64]) -> Tensor:
    """Mean of the values without -1, which marks classes without targets."""
    values = values[values > -1]
    return torch.tensor(values.mean() if values.size else -1.0, dtype=torch.float32)
