#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

import numpy as np

from lightly_train._transforms.keypoint_labels import KeypointLabels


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

    def test_unlabel_outside(self) -> None:
        labels = _labels([[[0.1, 0.2], [1.5, 0.5]], [[2.0, 0.5], [0.5, -1.0]]])
        labels = labels.unlabel_outside()
        assert labels.visibility.tolist() == [[2, 0], [0, 0]]
        assert labels.is_labeled().tolist() == [True, False]
