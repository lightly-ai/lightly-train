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

from lightly_train._metrics.oriented_object_detection.task_metric import (
    OrientedObjectDetectionTaskMetric,
    OrientedObjectDetectionTaskMetricArgs,
)
from lightly_train._metrics.task_metric import TORCHMETRICS_GEQ_1_5

pytestmark = pytest.mark.requires(TORCHMETRICS_GEQ_1_5)


class TestOrientedObjectDetectionTaskMetric:
    def test_compute_aggregated_values(self) -> None:
        metric = OrientedObjectDetectionTaskMetric(
            task_metric_args=OrientedObjectDetectionTaskMetricArgs(classwise=True),
            split="val",
            class_names=["cat"],
            loss_names=["loss"],
        )
        boxes = torch.tensor([[80.0, 80.0, 40.0, 20.0, 0.5]])
        labels = torch.tensor([0])

        metric.update_with_predictions(
            preds=[
                {
                    "boxes": boxes,
                    "scores": torch.tensor([0.9]),
                    "labels": labels,
                }
            ],
            target=[
                {
                    "boxes": boxes,
                    "labels": labels,
                }
            ],
        )
        metric.update_with_losses({"loss": torch.tensor(0.5)}, weight=1)
        result = metric.compute_aggregated_values()

        assert result.metric_values["val_loss"] == 0.5
        assert result.metric_values["val_metric_classwise/map_cat"] == 1.0
        assert result.watch_metric == "val_metric/map"
        assert result.watch_metric_value == 1.0
        assert result.watch_metric_mode == "max"
