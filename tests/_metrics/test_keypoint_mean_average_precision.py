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

from lightly_train._metrics.keypoint_mean_average_precision import (
    KeypointMeanAveragePrecision,
    KeypointMeanAveragePrecisionArgs,
)
from lightly_train._metrics.task_metric import TORCHMETRICS_GEQ_1_5

pytestmark = pytest.mark.requires(TORCHMETRICS_GEQ_1_5)


def _create_metric(class_metrics: bool = False) -> KeypointMeanAveragePrecision:
    return KeypointMeanAveragePrecision(
        prefix="val_metric",
        class_names=["cat", "dog"],
        oks_sigmas=[0.1, 0.1],
        class_metrics=class_metrics,
    )


def _create_target(
    keypoints: Tensor, label: int = 0, visibility: int = 2
) -> dict[str, Tensor]:
    n = len(keypoints)
    return {
        "labels": torch.full((n,), label),
        "boxes": torch.tensor([[100.0, 100.0, 80.0, 80.0]]).repeat(n, 1),
        # A medium sized object in COCO.
        "areas": torch.full((n,), 50.0**2),
        "keypoints": keypoints,
        "keypoint_visibility": torch.full((n, 2), visibility),
    }


def _create_preds(
    keypoints: Tensor, label: int = 0, score: float = 0.9
) -> dict[str, Tensor]:
    n = len(keypoints)
    return {
        "labels": torch.full((n,), label),
        "scores": torch.full((n,), score),
        "keypoints": keypoints,
    }


_KEYPOINTS = torch.tensor([[[80.0, 80.0], [130.0, 130.0]]])


class TestKeypointMeanAveragePrecisionArgs:
    def test_get_metric_names(self) -> None:
        args = KeypointMeanAveragePrecisionArgs()
        metric = args.get_torchmetrics_instances(
            classwise=False,
            prefix="val_metric",
            class_names=["cat"],
            oks_sigmas=[0.1, 0.1],
        )["map"]

        metric.update([_create_preds(_KEYPOINTS)], [_create_target(_KEYPOINTS)])

        assert set(metric.compute()) == {
            f"val_metric/{name}" for name in args.get_metric_names()
        }


class TestKeypointMeanAveragePrecision:
    def test_compute__perfect_predictions(self) -> None:
        metric = _create_metric(class_metrics=True)

        metric.update([_create_preds(_KEYPOINTS)], [_create_target(_KEYPOINTS)])

        assert {name: value.item() for name, value in metric.compute().items()} == {
            "val_metric/map": 1.0,
            "val_metric/map_50": 1.0,
            "val_metric/map_75": 1.0,
            "val_metric/map_medium": 1.0,
            # No targets.
            "val_metric/map_large": -1.0,
            "val_metric/mar": 1.0,
            "val_metric/mar_medium": 1.0,
            "val_metric/mar_large": -1.0,
            "val_metric_classwise/map_cat": 1.0,
            "val_metric_classwise/map_dog": -1.0,
        }

    def test_compute__oks_threshold(self) -> None:
        metric = _create_metric()
        # OKS = exp(-distance^2 / (2 * (2 * sigma)^2 * area)) = 0.72
        distance = (0.3285 * 2 * 0.2**2 * 50**2) ** 0.5
        preds = _create_preds(_KEYPOINTS + torch.tensor([distance, 0.0]))

        metric.update([preds], [_create_target(_KEYPOINTS)])
        result = metric.compute()

        # Correct for the thresholds 0.5, 0.55, 0.6, 0.65, and 0.7.
        assert result["val_metric/map_50"] == 1.0
        assert result["val_metric/map_75"] == 0.0
        assert result["val_metric/map"].item() == pytest.approx(0.5)

    def test_compute__matches_within_image_and_class(self) -> None:
        metric = _create_metric(class_metrics=True)
        empty = _KEYPOINTS[:0]

        # The predictions of the second image belong to the target of the first image.
        metric.update(
            [
                _create_preds(empty),
                _create_preds(_KEYPOINTS),
                _create_preds(_KEYPOINTS, label=1),
            ],
            [
                _create_target(_KEYPOINTS),
                _create_target(empty),
                _create_target(_KEYPOINTS, label=1),
            ],
        )
        result = metric.compute()

        assert result["val_metric_classwise/map_cat"] == 0.0
        assert result["val_metric_classwise/map_dog"] == 1.0
        assert result["val_metric/map"].item() == pytest.approx(0.5)

    def test_compute__ignores_targets_without_labeled_keypoints(self) -> None:
        metric = _create_metric()
        unlabeled = _create_target(torch.zeros(1, 2, 2), visibility=0)

        # The higher scoring prediction is inside of the box of the unlabeled target.
        metric.update(
            [
                _create_preds(_KEYPOINTS, score=0.9),
                _create_preds(_KEYPOINTS, score=0.5),
            ],
            [unlabeled, _create_target(_KEYPOINTS)],
        )

        assert metric.compute()["val_metric/map"] == 1.0

    def test_compute__no_targets(self) -> None:
        metric = _create_metric()

        metric.update([_create_preds(_KEYPOINTS)], [_create_target(_KEYPOINTS[:0])])

        assert metric.compute()["val_metric/map"] == -1.0

    def test_compute__no_predictions(self) -> None:
        metric = _create_metric()

        metric.update([_create_preds(_KEYPOINTS[:0])], [_create_target(_KEYPOINTS)])

        assert metric.compute()["val_metric/map"] == 0.0

    def test_reset(self) -> None:
        metric = _create_metric()
        metric.update([_create_preds(_KEYPOINTS[:0])], [_create_target(_KEYPOINTS)])
        metric.reset()

        metric.update([_create_preds(_KEYPOINTS)], [_create_target(_KEYPOINTS)])

        assert metric.compute()["val_metric/map"] == 1.0
