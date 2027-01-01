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

from lightly_train._metrics.keypoint_detection.task_metric import (
    KeypointDetectionTaskMetric,
    KeypointDetectionTaskMetricArgs,
)
from lightly_train._metrics.task_metric import TORCHMETRICS_GEQ_1_5

pytestmark = pytest.mark.requires(TORCHMETRICS_GEQ_1_5)


class TestKeypointDetectionTaskMetric:
    def test_compute_aggregated_values(self) -> None:
        metric = KeypointDetectionTaskMetric(
            task_metric_args=KeypointDetectionTaskMetricArgs(classwise=True),
            split="val",
            class_names=["cat"],
            oks_sigmas=[0.1, 0.1],
            loss_names=["loss"],
        )
        keypoints = torch.tensor([[[80.0, 80.0], [130.0, 130.0]]])
        labels = torch.tensor([0])

        metric.update_with_predictions(
            preds=[
                {
                    "keypoints": keypoints,
                    "scores": torch.tensor([0.9]),
                    "labels": labels,
                }
            ],
            target=[
                {
                    "keypoints": keypoints,
                    "keypoint_visibility": torch.tensor([[1, 2]]),
                    "boxes": torch.tensor([[105.0, 105.0, 60.0, 60.0]]),
                    "areas": torch.tensor([2500.0]),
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
