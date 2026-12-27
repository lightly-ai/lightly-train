#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

import torch
from torch import Tensor

from lightly_train._visualize import utils
from lightly_train._visualize.keypoint_detection import (
    KeypointDetectionTaskStepVisualization,
    plot_keypoint_detection_labels,
    plot_keypoint_detection_predictions,
)
from lightly_train.types import KeypointDetectionBatch

_BLACK = (0, 0, 0)
_CLASS_NAMES = {0: "cat", 1: "dog"}


def _create_batch(visibility: Tensor) -> KeypointDetectionBatch:
    return {
        "image_path": ["a.png"],
        "image": torch.zeros(1, 3, 128, 128),
        "bboxes": [torch.tensor([[0.5, 0.75, 0.8, 0.4]])],
        "classes": [torch.tensor([1])],
        "keypoints": [torch.tensor([[[0.25, 0.75], [0.75, 0.75]]])],
        "keypoint_visibility": [visibility],
        "areas": [torch.tensor([0.1])],
        "original_size": [(128, 128)],
    }


def test_plot_keypoint_detection_labels__draws_labeled_keypoints() -> None:
    image = plot_keypoint_detection_labels(
        batch=_create_batch(visibility=torch.tensor([[2, 0]])),
        class_names=_CLASS_NAMES,
        max_images=4,
        image_normalize=None,
    )

    assert image.getpixel((32, 96)) == utils._get_class_color(1)
    assert image.getpixel((96, 96)) == _BLACK


def test_plot_keypoint_detection_labels__image_normalize() -> None:
    image = plot_keypoint_detection_labels(
        batch=_create_batch(visibility=torch.tensor([[2, 2]])),
        class_names=_CLASS_NAMES,
        max_images=4,
        image_normalize={"mean": (1.0, 1.0, 1.0), "std": (1.0, 1.0, 1.0)},
    )

    assert image.getpixel((64, 10)) == (255, 255, 255)


def test_plot_keypoint_detection_predictions__score_threshold() -> None:
    image = plot_keypoint_detection_predictions(
        batch=_create_batch(visibility=torch.tensor([[2, 2]])),
        predictions=[
            {
                "labels": torch.tensor([1, 0]),
                "scores": torch.tensor([0.9, 0.1]),
                "keypoints": torch.tensor(
                    [[[0.25, 0.5], [0.75, 0.9]], [[0.5, 0.6], [0.6, 0.7]]]
                ),
            }
        ],
        class_names=_CLASS_NAMES,
        max_images=4,
        image_normalize=None,
        score_threshold=0.5,
    )

    assert image.getpixel((96, 115)) == utils._get_class_color(1)
    assert image.getpixel((77, 90)) == _BLACK


class TestKeypointDetectionTaskStepVisualization:
    def test_create_prediction_image__no_instances(self) -> None:
        visualization = KeypointDetectionTaskStepVisualization(
            batch=_create_batch(visibility=torch.tensor([[2, 2]])),
            class_names=_CLASS_NAMES,
            image_normalize=None,
            max_images=4,
            score_threshold=0.5,
            predictions=[
                {
                    "labels": torch.zeros(0, dtype=torch.long),
                    "scores": torch.zeros(0),
                    "keypoints": torch.zeros(0, 2, 2),
                }
            ],
        )

        image = visualization.create_prediction_image()

        assert image is not None
        assert image.size == (128, 128)

    def test_create_prediction_image__no_predictions(self) -> None:
        visualization = KeypointDetectionTaskStepVisualization(
            batch=_create_batch(visibility=torch.tensor([[2, 2]])),
            class_names=_CLASS_NAMES,
            image_normalize=None,
            max_images=4,
            score_threshold=0.5,
        )

        assert visualization.create_prediction_image() is None
        assert visualization.create_label_image() is not None
