#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray

from lightly_train.types import (
    NDArrayAreas,
    NDArrayKeypoints,
    NDArrayKeypointVisibility,
)

# Relative to the image size. Keeps keypoints that are slightly outside of the image or
# box, for example because of rounding.
BORDER_TOLERANCE = 0.01


@dataclass(frozen=True)
class KeypointLabels:
    """Keypoint labels of the instances in an image, aligned with the boxes.

    Attributes:
        keypoints: Normalized (x, y) with shape (n_instances, n_keypoints, 2).
        visibility: Flags with shape (n_instances, n_keypoints).
        area_ratios: Instance area divided by box area with shape (n_instances,).
    """

    keypoints: NDArrayKeypoints
    visibility: NDArrayKeypointVisibility
    area_ratios: NDArrayAreas

    def __post_init__(self) -> None:
        assert self.keypoints.shape == (*self.visibility.shape, 2)
        assert self.area_ratios.shape == self.visibility.shape[:1]

    def __len__(self) -> int:
        return len(self.keypoints)

    @staticmethod
    def concatenate(labels: Sequence[KeypointLabels]) -> KeypointLabels:
        return replace(
            labels[0],
            keypoints=np.concatenate([label.keypoints for label in labels]),
            visibility=np.concatenate([label.visibility for label in labels]),
            area_ratios=np.concatenate([label.area_ratios for label in labels]),
        )

    def select(self, indices: NDArray[np.int64] | NDArray[np.bool_]) -> KeypointLabels:
        """Returns the instances at the given indices or boolean mask."""
        return replace(
            self,
            keypoints=self.keypoints[indices],
            visibility=self.visibility[indices],
            area_ratios=self.area_ratios[indices],
        )

    def is_labeled(self) -> NDArray[np.bool_]:
        """Returns a mask of the instances with at least one labeled keypoint."""
        is_labeled: NDArray[np.bool_] = np.any(self.visibility > 0, axis=1)
        return is_labeled

    def move(self, keypoints: NDArrayKeypoints) -> KeypointLabels:
        """Returns labels with new keypoint positions.

        Keypoints that leave the image become unlabeled. Keypoints that were annotated
        outside of the image stay labeled.
        """
        left_image = _is_inside(self.keypoints) & ~_is_inside(keypoints)
        return replace(self, keypoints=keypoints)._unlabel(left_image)

    def correct_area_ratios(
        self, bbox_sizes: NDArray[np.float64], matrix: NDArray[np.float64]
    ) -> KeypointLabels:
        """Returns labels with area ratios for the boxes after a linear transform.

        Rotations enlarge the axis-aligned boxes but not the instances.

        Args:
            bbox_sizes: Box (width, height) in pixels before the transform.
            matrix: Transform matrix with shape (2, 2).
        """
        areas = bbox_sizes.prod(axis=1) * abs(np.linalg.det(matrix))
        transformed_bbox_areas = (bbox_sizes @ np.abs(matrix).T).prod(axis=1)
        return replace(
            self, area_ratios=self.area_ratios * areas / transformed_bbox_areas
        )

    def unlabel_outside(self) -> KeypointLabels:
        """Returns labels where all keypoints outside of the image are unlabeled."""
        return self._unlabel(~_is_inside(self.keypoints))

    def _unlabel(self, mask: NDArray[np.bool_]) -> KeypointLabels:
        visibility = np.where(mask, 0, self.visibility)
        return replace(
            self,
            keypoints=np.where(visibility[..., None] > 0, self.keypoints, 0.0),
            visibility=visibility,
        )


class BoxCornerLabels(KeypointLabels):
    """Corners of oriented boxes. Corners stay labeled outside of the image."""

    @staticmethod
    def from_corners(corners: NDArrayKeypoints) -> BoxCornerLabels:
        """Creates labels from normalized corners with shape (n_boxes, 4, 2)."""
        return BoxCornerLabels(
            keypoints=corners,
            visibility=np.full(corners.shape[:2], 2, dtype=np.int64),
            area_ratios=np.ones(len(corners), dtype=np.float64),
        )

    def _unlabel(self, mask: NDArray[np.bool_]) -> KeypointLabels:
        return self


def _is_inside(keypoints: NDArrayKeypoints) -> NDArray[np.bool_]:
    is_inside: NDArray[np.bool_] = np.all(
        (keypoints >= -BORDER_TOLERANCE) & (keypoints <= 1.0 + BORDER_TOLERANCE),
        axis=-1,
    )
    return is_inside
