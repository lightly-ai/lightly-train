#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import Field
from torch import Tensor
from torchmetrics import MetricCollection as TorchmetricsMetricCollection

from lightly_train._metrics.keypoint_mean_average_precision import (
    KeypointMeanAveragePrecisionArgs,
)
from lightly_train._metrics.loss_metric_collection import LossMetricCollection
from lightly_train._metrics.task_metric import (
    AggregatedMetricValues,
    TaskMetric,
    TaskMetricArgs,
    get_watch_metric_mode,
)


class KeypointDetectionTaskMetricArgs(TaskMetricArgs):
    watch_metric: str = "val_metric/map"
    classwise: bool = False
    train: bool = False
    map: KeypointMeanAveragePrecisionArgs | None = Field(
        default_factory=KeypointMeanAveragePrecisionArgs
    )


class KeypointDetectionTaskMetric(TaskMetric):
    """Container for all metrics for keypoint detection tasks."""

    def __init__(
        self,
        *,
        task_metric_args: KeypointDetectionTaskMetricArgs,
        split: str,
        class_names: Sequence[str],
        oks_sigmas: Sequence[float],
        loss_names: Sequence[str],
        train_loss_running_mean_window: int | None = None,
        init_metrics: bool | None = None,
    ) -> None:
        """Initialize keypoint detection metrics container.

        Args:
            task_metric_args: Metrics configuration
            split: Split name (e.g., "val", "train")
            class_names: Class names for all metrics
            oks_sigmas: OKS tolerance per keypoint
            loss_names: Names of losses to track
            train_loss_running_mean_window:
                Window size for the running mean of training losses.
                Required when split == "train", ignored for other splits.
            init_metrics:
                Whether to initialize metrics. If None, uses task_metric_args.train
                for the train split and True for other splits.
        """
        super().__init__(task_metric_args=task_metric_args)
        self.split = split
        self.class_names = class_names
        self.watch_metric = task_metric_args.watch_metric
        self.watch_metric_mode = get_watch_metric_mode(
            task_metric_args, list(loss_names), task_metric_args.watch_metric
        )

        if init_metrics is None:
            init_metrics = task_metric_args.train if split == "train" else True

        metrics = {}
        if init_metrics and task_metric_args.map is not None:
            metrics.update(
                task_metric_args.map.get_torchmetrics_instances(
                    classwise=task_metric_args.classwise,
                    prefix=f"{split}_metric",
                    class_names=class_names,
                    oks_sigmas=oks_sigmas,
                )
            )
        self.metrics = TorchmetricsMetricCollection(metrics)  # type: ignore
        self.loss_metrics = LossMetricCollection(
            split=split,
            loss_names=loss_names,
            train_loss_running_mean_window=train_loss_running_mean_window,
        )

    def update_with_predictions(
        self,
        preds: Sequence[Mapping[str, Any]],
        target: Sequence[Mapping[str, Any]],
    ) -> None:
        """Update all metrics with inputs.

        Args:
            preds:
                List of prediction dictionaries with keys "keypoints", "scores",
                "labels"
            target:
                List of target dictionaries with keys "keypoints",
                "keypoint_visibility", "boxes", "areas", "labels"
        """
        self.metrics.update(preds, target)

    def update_with_losses(self, loss_dict: Mapping[str, Tensor], weight: int) -> None:
        self.loss_metrics.update(loss_dict=loss_dict, weight=weight)

    def compute_aggregated_values(self) -> AggregatedMetricValues:
        """Compute all metrics and return combined results."""
        result = self.loss_metrics.compute()
        result.update(self.metrics.compute())
        result = {name: float(value) for name, value in result.items()}
        best_val = result.get(self.watch_metric)
        return AggregatedMetricValues(
            metric_values=result,
            watch_metric=self.watch_metric if best_val is not None else None,
            watch_metric_value=float(best_val) if best_val is not None else None,
            watch_metric_mode=self.watch_metric_mode if best_val is not None else None,
            best_head_name=None,
            best_head_metric_values=None,
        )
