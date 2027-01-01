#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

import math

import torch

from lightly_train._visualize import utils
from lightly_train._visualize.oriented_object_detection import (
    OrientedObjectDetectionTaskStepVisualization,
    plot_oriented_object_detection_labels,
    plot_oriented_object_detection_predictions,
)
from lightly_train.types import OrientedObjectDetectionBatch

_BLACK = (0, 0, 0)
_CLASS_NAMES = {0: "cat", 1: "dog"}


def _create_batch() -> OrientedObjectDetectionBatch:
    return {
        "image_path": ["a.png"],
        "image": torch.zeros(1, 3, 128, 128),
        "bboxes": [torch.tensor([[64.0, 80.0, 60.0, 20.0, math.pi / 2]])],
        "classes": [torch.tensor([1])],
        "original_size": [(128, 128)],
    }


def test_plot_oriented_object_detection_labels() -> None:
    image = plot_oriented_object_detection_labels(
        batch=_create_batch(),
        class_names=_CLASS_NAMES,
        max_images=4,
        image_normalize=None,
    )

    # The long side of the box is vertical.
    assert image.getpixel((54, 90)) == utils._get_class_color(1)
    assert image.getpixel((64, 110)) == utils._get_class_color(1)
    assert image.getpixel((34, 80)) == _BLACK


def test_plot_oriented_object_detection_predictions__score_threshold() -> None:
    image = plot_oriented_object_detection_predictions(
        batch=_create_batch(),
        predictions=[
            {
                "labels": torch.tensor([1, 0]),
                "scores": torch.tensor([0.9, 0.1]),
                "bboxes": torch.tensor(
                    [[64.0, 80.0, 60.0, 20.0, 0.0], [64.0, 110.0, 60.0, 20.0, 0.0]]
                ),
            }
        ],
        class_names=_CLASS_NAMES,
        max_images=4,
        image_normalize=None,
        score_threshold=0.5,
    )

    assert image.getpixel((80, 90)) == utils._get_class_color(1)
    assert image.getpixel((80, 120)) == _BLACK


class TestOrientedObjectDetectionTaskStepVisualization:
    def test_create_prediction_image__no_instances(self) -> None:
        visualization = OrientedObjectDetectionTaskStepVisualization(
            batch=_create_batch(),
            class_names=_CLASS_NAMES,
            image_normalize=None,
            max_images=4,
            score_threshold=0.5,
            predictions=[
                {
                    "labels": torch.zeros(0, dtype=torch.long),
                    "scores": torch.zeros(0),
                    "bboxes": torch.zeros(0, 5),
                }
            ],
        )

        image = visualization.create_prediction_image()

        assert image is not None
        assert image.size == (128, 128)

    def test_create_prediction_image__no_predictions(self) -> None:
        visualization = OrientedObjectDetectionTaskStepVisualization(
            batch=_create_batch(),
            class_names=_CLASS_NAMES,
            image_normalize=None,
            max_images=4,
            score_threshold=0.5,
        )

        assert visualization.create_prediction_image() is None
        assert visualization.create_label_image() is not None
