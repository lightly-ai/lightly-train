#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from lightly_train._transforms.copyblend import CopyBlend
from lightly_train._transforms.keypoint_labels import KeypointLabels


def _make_item(
    *,
    image: NDArray[np.uint8] | NDArray[np.float32],
    bboxes: NDArray[np.float64],
    class_labels: NDArray[np.int64],
) -> dict[str, Any]:
    return {"image": image, "bboxes": bboxes, "class_labels": class_labels}


class TestCopyBlend:
    def test__call__returns_input_unchanged_when_pool_empty(self) -> None:
        np.random.seed(0)
        image = np.full((32, 32, 3), 127, dtype=np.uint8)
        empty_bboxes = np.zeros((0, 4), dtype=np.float64)
        empty_labels = np.zeros((0,), dtype=np.int64)
        batch = [
            _make_item(
                image=image.copy(), bboxes=empty_bboxes, class_labels=empty_labels
            ),
            _make_item(
                image=image.copy(), bboxes=empty_bboxes, class_labels=empty_labels
            ),
        ]

        transform = CopyBlend(area_threshold=1, num_objects=1, expand_ratios=(0.0, 0.0))
        result = transform(batch=batch)

        assert result is batch

    def test__call__returns_input_unchanged_when_all_boxes_below_area_threshold(
        self,
    ) -> None:
        np.random.seed(0)
        image = np.full((32, 32, 3), 127, dtype=np.uint8)
        bboxes = np.array([[0.5, 0.5, 0.1, 0.1]], dtype=np.float64)
        labels = np.array([1], dtype=np.int64)
        batch = [
            _make_item(image=image.copy(), bboxes=bboxes, class_labels=labels),
            _make_item(image=image.copy(), bboxes=bboxes, class_labels=labels),
        ]

        # area_threshold is much larger than any possible object area in a 32x32 image.
        transform = CopyBlend(
            area_threshold=10_000, num_objects=1, expand_ratios=(0.0, 0.0)
        )
        result = transform(batch=batch)

        assert result is batch

    def test__call__blends_and_appends_boxes(self) -> None:
        np.random.seed(0)
        image_a = np.full((32, 32, 3), 50, dtype=np.uint8)
        image_b = np.full((32, 32, 3), 200, dtype=np.uint8)
        bbox = np.array([[0.5, 0.5, 0.25, 0.25]], dtype=np.float64)
        label = np.array([3], dtype=np.int64)
        batch = [
            _make_item(image=image_a, bboxes=bbox.copy(), class_labels=label.copy()),
            _make_item(image=image_b, bboxes=bbox.copy(), class_labels=label.copy()),
        ]

        transform = CopyBlend(
            area_threshold=1,
            num_objects=1,
            expand_ratios=(0.0, 0.0),
            beta_range=(0.5, 0.5),
        )
        result = transform(batch=batch)

        assert len(result) == 2
        for original, updated in zip(batch, result):
            assert updated["image"].shape == original["image"].shape
            assert updated["image"].dtype == original["image"].dtype

            assert updated["bboxes"].shape == (2, 4)
            assert updated["bboxes"].dtype == np.float64
            appended_bbox = updated["bboxes"][-1]
            assert appended_bbox.shape == (4,)
            assert np.all(appended_bbox >= 0.0)
            assert np.all(appended_bbox <= 1.0)

            assert updated["class_labels"].shape == (2,)
            assert updated["class_labels"].dtype == np.int64

    def test__call__keypoints_move_with_pixels(self) -> None:
        np.random.seed(0)
        size = 32
        # The first two channels contain the pixel coordinates.
        image = np.ones((size, size, 3), dtype=np.float32)
        image[..., 1], image[..., 0] = np.mgrid[:size, :size]
        # The box edges are not aligned with the pixels.
        bbox = np.array([[10.9, 8.7, 20.2, 19.4]]) / size
        bbox = np.concatenate(
            [(bbox[:, :2] + bbox[:, 2:]) / 2, bbox[:, 2:] - bbox[:, :2]], axis=1
        )
        keypoint = np.array([15.3, 12.6])
        item = _make_item(
            image=image, bboxes=bbox, class_labels=np.array([0], dtype=np.int64)
        )
        item["keypoint_labels"] = KeypointLabels(
            keypoints=keypoint.reshape(1, 1, 2) / size,
            visibility=np.array([[2]]),
            area_ratios=np.array([1.0]),
        )
        empty_item = _make_item(
            image=np.zeros_like(image),
            bboxes=np.zeros((0, 4)),
            class_labels=np.zeros((0,), dtype=np.int64),
        )
        empty_item["keypoint_labels"] = item["keypoint_labels"].select(
            np.array([], dtype=np.int64)
        )

        transform = CopyBlend(
            area_threshold=1,
            num_objects=1,
            expand_ratios=(0.0, 0.0),
            beta_range=(0.0, 0.0),
        )
        result = transform(batch=[item, empty_item])[1]

        y, x = np.argwhere(result["image"][..., 2] > 0)[0]
        shift = np.array([x, y]) - result["image"][y, x, :2]
        assert np.any(shift != 0)
        np.testing.assert_allclose(
            result["keypoint_labels"].keypoints[0, 0] * size, keypoint + shift
        )

    @pytest.mark.parametrize(
        "area_threshold_image_size, expected",
        # The objects have areas of 64 and 256 pixels in a 64x64 image.
        [(None, 2), ((64, 64), 2), ((32, 32), 1), ((32, 64), 2), ((16, 16), 0)],
    )
    def test__call____area_threshold_image_size(
        self, area_threshold_image_size: tuple[int, int] | None, expected: int
    ) -> None:
        batch = [
            _make_item(
                image=np.zeros((64, 64, 3), dtype=np.uint8),
                bboxes=np.array([[0.25, 0.25, 0.125, 0.125], [0.5, 0.5, 0.25, 0.25]]),
                class_labels=np.array([0, 1]),
            )
        ]
        transform = CopyBlend(
            area_threshold=30,
            num_objects=10,
            expand_ratios=(0.0, 0.0),
            area_threshold_image_size=area_threshold_image_size,
        )
        result = transform(batch=batch)
        assert len(result[0]["bboxes"]) - 2 == expected
