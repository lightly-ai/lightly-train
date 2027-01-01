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
from numpy.typing import NDArray

from lightly_train._transforms.keypoint_labels import BoxCornerLabels, KeypointLabels


def _labels(keypoints: list[list[list[float]]]) -> KeypointLabels:
    keypoints_np = np.array(keypoints, dtype=np.float64)
    return KeypointLabels(
        keypoints=keypoints_np,
        visibility=np.full(keypoints_np.shape[:2], 2, dtype=np.int64),
        area_ratios=np.arange(1, len(keypoints) + 1, dtype=np.float64),
    )


class TestKeypointLabels:
    def test_concatenate(self) -> None:
        labels = KeypointLabels.concatenate(
            [_labels([[[0.1, 0.2]]]), _labels([[[0.3, 0.4]], [[0.5, 0.6]]])]
        )
        assert labels.keypoints.tolist() == [[[0.1, 0.2]], [[0.3, 0.4]], [[0.5, 0.6]]]
        assert labels.area_ratios.tolist() == [1, 1, 2]

    def test_select(self) -> None:
        labels = _labels([[[0.1, 0.2]], [[0.3, 0.4]]]).select(np.array([1]))
        assert labels.keypoints.tolist() == [[[0.3, 0.4]]]
        assert labels.area_ratios.tolist() == [2]

    def test_move__unlabels_keypoints_leaving_image(self) -> None:
        labels = _labels([[[0.1, 0.2], [0.5, 0.5], [1.5, 0.5]]])
        moved = labels.move(labels.keypoints + [0.6, 0.0])
        # The last keypoint was already annotated outside of the image.
        assert moved.visibility.tolist() == [[2, 0, 2]]
        expected = np.array([[[0.7, 0.2], [0.0, 0.0], [2.1, 0.5]]])
        np.testing.assert_allclose(moved.keypoints, expected)

    @pytest.mark.parametrize(
        "matrix, expected",
        [
            ([[-2.0, 0.0], [0.0, 3.0]], 1.0),  # Flip and resize
            ([[0.0, 1.0], [-1.0, 0.0]], 1.0),  # Rotation by 90 degrees
            # Rotation by 45 degrees. The 20x100 box becomes a square.
            (np.array([[1.0, -1.0], [1.0, 1.0]]) / math.sqrt(2), 2000 / 7200),
        ],
    )
    def test_correct_area_ratios(
        self, matrix: NDArray[np.float64], expected: float
    ) -> None:
        labels = _labels([[[0.1, 0.2]]]).correct_area_ratios(
            bbox_sizes=np.array([[20.0, 100.0]]), matrix=np.array(matrix)
        )
        np.testing.assert_allclose(labels.area_ratios, [expected])

    def test_unlabel_outside(self) -> None:
        labels = _labels([[[0.1, 0.2], [1.5, 0.5]], [[2.0, 0.5], [0.5, -1.0]]])
        labels = labels.unlabel_outside()
        assert labels.visibility.tolist() == [[2, 0], [0, 0]]
        assert labels.is_labeled().tolist() == [True, False]


class TestBoxCornerLabels:
    def test_corners_outside_of_image_are_kept(self) -> None:
        corners = np.array([[[0.8, 0.1], [0.9, 0.1], [0.9, 0.2], [0.8, 0.2]]])
        labels = BoxCornerLabels.from_corners(corners)

        moved = BoxCornerLabels.concatenate([labels, labels]).select(np.array([1]))
        moved = moved.move(corners + [0.5, 0.0]).unlabel_outside()

        np.testing.assert_allclose(moved.keypoints, corners + [0.5, 0.0])
        assert moved.is_labeled().tolist() == [True]
