#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from torch import Tensor

from lightly_train._metrics.mean_average_precision import MeanAveragePrecision
from lightly_train._metrics.oriented_mean_average_precision import (
    OrientedMeanAveragePrecision,
    OrientedMeanAveragePrecisionArgs,
    _match,
)
from lightly_train._metrics.task_metric import TORCHMETRICS_GEQ_1_5

pytestmark = pytest.mark.requires(TORCHMETRICS_GEQ_1_5)

_BOX = [100.0, 100.0, 80.0, 20.0, 0.5]


def _create_metric(
    class_metrics: bool = False, max_detections: int = 300
) -> OrientedMeanAveragePrecision:
    return OrientedMeanAveragePrecision(
        prefix="val_metric",
        class_names=["plane", "ship"],
        class_metrics=class_metrics,
        max_detections=max_detections,
    )


def _create_target(boxes: list[list[float]], label: int = 0) -> dict[str, Tensor]:
    return {
        "labels": torch.full((len(boxes),), label),
        "boxes": torch.tensor(boxes).reshape(-1, 5),
    }


def _create_preds(
    boxes: list[list[float]], scores: list[float], label: int = 0
) -> dict[str, Tensor]:
    return {**_create_target(boxes, label), "scores": torch.tensor(scores)}


class TestOrientedMeanAveragePrecisionArgs:
    def test_get_metric_names(self) -> None:
        args = OrientedMeanAveragePrecisionArgs()
        metric = args.get_torchmetrics_instances(
            classwise=False, prefix="val_metric", class_names=["plane"]
        )["map"]
        metric.update([_create_preds([_BOX], [0.9])], [_create_target([_BOX])])

        assert set(metric.compute()) == {
            f"val_metric/{name}" for name in args.get_metric_names()
        }


class TestOrientedMeanAveragePrecision:
    def test_compute__perfect(self) -> None:
        metric = _create_metric()
        # The same rectangle with swapped sides.
        box = [100.0, 100.0, 20.0, 80.0, 0.5 + math.pi / 2]
        metric.update([_create_preds([box], [0.9])], [_create_target([_BOX])])

        assert all(value == 1 for value in metric.compute().values())

    def test_compute__wrong_angle(self) -> None:
        metric = _create_metric()
        # IoU is 0.143. The axis-aligned IoU ignores the angle and is 1.
        box = [100.0, 100.0, 80.0, 20.0, 0.5 + math.pi / 2]
        metric.update([_create_preds([box], [0.9])], [_create_target([_BOX])])

        assert all(value == 0 for value in metric.compute().values())

    def test_compute__thresholds(self) -> None:
        metric = _create_metric()
        # IoU is 0.8 / 1.2 = 0.67, which is above 4 of the 10 thresholds.
        target, pred = [50.0, 50.0, 100.0, 20.0, 0.0], [70.0, 50.0, 100.0, 20.0, 0.0]
        metric.update([_create_preds([pred], [0.9])], [_create_target([target])])

        result = metric.compute()

        assert result["val_metric/map_50"] == 1
        assert result["val_metric/map_75"] == 0
        assert result["val_metric/map"] == pytest.approx(0.4)

    def test_compute__voc07(self) -> None:
        metric = _create_metric()
        other_box = [300.0, 300.0, 80.0, 20.0, 0.5]
        metric.update(
            [_create_preds([_BOX], [0.9])], [_create_target([_BOX, other_box])]
        )

        result = metric.compute()

        # Precision is 1 up to a recall of 0.5.
        assert result["val_metric/map_50"] == pytest.approx(51 / 101)
        assert result["val_metric/map_50_voc07"] == pytest.approx(6 / 11)
        assert result["val_metric/mar"] == pytest.approx(0.5)

    def test_compute__max_detections(self) -> None:
        metric = _create_metric(max_detections=1)
        wrong_box = [300.0, 300.0, 80.0, 20.0, 0.5]
        metric.update(
            [_create_preds([_BOX, wrong_box], [0.5, 0.9])], [_create_target([_BOX])]
        )

        assert metric.compute()["val_metric/map"] == 0

    def test_compute__axis_aligned(self) -> None:
        generator = torch.Generator().manual_seed(0)
        metric = _create_metric(max_detections=100)
        expected_metric = MeanAveragePrecision(
            prefix="val_metric",
            class_names=["plane", "ship"],
            box_format="cxcywh",
            backend="pycocotools",
        )
        for _ in range(20):
            n, extra = 8, 4
            boxes = torch.rand(n, 4, generator=generator) * 100 + 20
            labels = torch.randint(0, 2, (n,), generator=generator)
            noise = torch.randn(n, 4, generator=generator) * 6
            extra_boxes = torch.rand(extra, 4, generator=generator) * 100 + 20
            extra_labels = torch.randint(0, 2, (extra,), generator=generator)
            preds = {
                "boxes": torch.cat([boxes + noise, extra_boxes]),
                "labels": torch.cat([labels, extra_labels]),
                "scores": torch.rand(n + extra, generator=generator),
            }
            target = {"boxes": boxes, "labels": labels}
            expected_metric.update([preds], [target])
            metric.update([_add_zero_angle(preds)], [_add_zero_angle(target)])

        result, expected = metric.compute(), expected_metric.compute()

        assert 0.1 < result["val_metric/map"] < 0.9
        for name in ["map", "map_50", "map_75"]:
            key = f"val_metric/{name}"
            assert result[key] == pytest.approx(float(expected[key]), abs=1e-6)

    def test_compute__class_metrics(self) -> None:
        metric = _create_metric(class_metrics=True)
        metric.update(
            [_create_preds([_BOX], [0.9], label=0), _create_preds([], [], label=1)],
            [_create_target([_BOX], label=0), _create_target([_BOX], label=1)],
        )

        result = metric.compute()

        assert result["val_metric/map"] == 0.5
        assert result["val_metric_classwise/map_plane"] == 1
        assert result["val_metric_classwise/map_ship"] == 0

    def test_compute__default_max_detections(self) -> None:
        args = OrientedMeanAveragePrecisionArgs()
        metric = args.get_torchmetrics_instances(
            classwise=False, prefix="val_metric", class_names=["plane"]
        )["map"]
        boxes = [[50.0 * i, 0.0, 40.0, 20.0, 0.5] for i in range(300)]
        metric.update([_create_preds(boxes, [0.9] * 300)], [_create_target(boxes)])

        assert metric.compute()["val_metric/mar"] == 1

    def test_compute__large_boxes(self) -> None:
        metric = _create_metric()
        box = [5000.0, 5000.0, 4000.0, 2000.0, 0.5]
        metric.update([_create_preds([box], [0.9])], [_create_target([box])])

        assert metric.compute()["val_metric/map"] == 1

    def test_compute__no_images(self) -> None:
        metric = _create_metric(class_metrics=True)
        metric.update([], [])

        assert all(value == -1 for value in metric.compute().values())

    def test_compute__no_targets(self) -> None:
        metric = _create_metric()
        metric.update([_create_preds([_BOX], [0.9])], [_create_target([])])

        assert all(value == -1 for value in metric.compute().values())


def test__match__prefers_available_target() -> None:
    ious = np.array([[0.9, 0.6], [0.8, 0.7], [0.4, 0.3]])

    matches = _match(ious=ious, thresholds=np.array([0.5, 0.75, 0.95]))

    # The second prediction falls back to the second target.
    assert matches.tolist() == [
        [True, True, False],
        [True, False, False],
        [False, False, False],
    ]


def _add_zero_angle(instances: dict[str, Tensor]) -> dict[str, Tensor]:
    boxes = instances["boxes"]
    return {**instances, "boxes": torch.cat([boxes, boxes.new_zeros(len(boxes), 1)], 1)}
