#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

from typing import Any, Dict, List, Optional

import pytest

from lightly_train._data import keypoint_helpers


@pytest.mark.parametrize(
    "visibility, expected",
    [
        (0, keypoint_helpers.Visibility.UNLABELED),
        (1, keypoint_helpers.Visibility.OCCLUDED),
        (2, keypoint_helpers.Visibility.VISIBLE),
        # Exporters commonly write the flag as a float.
        (0.0, keypoint_helpers.Visibility.UNLABELED),
        (2.0, keypoint_helpers.Visibility.VISIBLE),
    ],
)
def test_parse_visibility__valid(
    visibility: float, expected: keypoint_helpers.Visibility
) -> None:
    assert keypoint_helpers.parse_visibility(visibility) is expected


@pytest.mark.parametrize("visibility", [1.9, 0.5, -1, 3, 2.5])
def test_parse_visibility__invalid(visibility: float) -> None:
    assert keypoint_helpers.parse_visibility(visibility) is None


@pytest.mark.parametrize("visibility", [None, "abc", True, float("nan"), float("inf")])
def test_parse_visibility__not_a_number(visibility: Any) -> None:
    assert keypoint_helpers.parse_visibility(visibility) is None


def test_validate_kpt_shape__valid() -> None:
    assert keypoint_helpers.validate_kpt_shape((17, 3)) == (17, 3)


@pytest.mark.parametrize("kpt_shape", [(0, 3), (3, 4)])
def test_validate_kpt_shape__invalid(kpt_shape: tuple[int, int]) -> None:
    with pytest.raises(ValueError):
        keypoint_helpers.validate_kpt_shape(kpt_shape)


def test_validate_flip_idx__valid() -> None:
    keypoint_helpers.validate_flip_idx([0, 2, 1], 3)


def test_validate_flip_idx__none() -> None:
    keypoint_helpers.validate_flip_idx(None, 3)


@pytest.mark.parametrize("flip_idx", [[0, 0, 2], [1, 2, 0]])
def test_validate_flip_idx__invalid(flip_idx: List[int]) -> None:
    with pytest.raises(ValueError, match="flip_idx"):
        keypoint_helpers.validate_flip_idx(flip_idx, 3)


def test_validate_kpt_names__valid() -> None:
    keypoint_helpers.validate_kpt_names(
        {0: ["nose", "left_eye", "right_eye"], 1: ["a", "b", "c"]}, 3
    )


def test_validate_kpt_names__none() -> None:
    keypoint_helpers.validate_kpt_names(None, 3)


def test_validate_kpt_names__invalid() -> None:
    with pytest.raises(ValueError, match="kpt_names"):
        keypoint_helpers.validate_kpt_names({0: ["a", "b"]}, 3)


def test_validate_kpt_oks_sigmas__valid() -> None:
    keypoint_helpers.validate_kpt_oks_sigmas([0.1, 0.2, 0.3], 3)


def test_validate_kpt_oks_sigmas__none() -> None:
    keypoint_helpers.validate_kpt_oks_sigmas(None, 3)


def test_validate_kpt_oks_sigmas__invalid() -> None:
    with pytest.raises(ValueError, match="kpt_oks_sigmas"):
        keypoint_helpers.validate_kpt_oks_sigmas([0.1, 0.0, 0.3], 3)


def test_resolve_oks_sigmas__configured() -> None:
    sigmas = [0.1] * 17
    assert keypoint_helpers.resolve_oks_sigmas(sigmas, num_keypoints=17) == sigmas


def test_resolve_oks_sigmas__default() -> None:
    assert keypoint_helpers.resolve_oks_sigmas(None, num_keypoints=4) == [0.25] * 4
    coco_sigmas = keypoint_helpers.resolve_oks_sigmas(None, num_keypoints=17)
    assert len(coco_sigmas) == 17
    assert coco_sigmas[0] == 0.026


def test_get_coco_num_keypoints__ignored_category_with_different_keypoints() -> None:
    categories: List[Dict[str, Any]] = [
        {"id": 1, "keypoints": ["a", "b"]},
        {"id": 2, "keypoints": ["a", "b", "c"]},
    ]
    assert keypoint_helpers.get_coco_num_keypoints(categories, [1]) == 2


def test_get_coco_num_keypoints__included_categories_with_different_keypoints() -> None:
    categories: List[Dict[str, Any]] = [
        {"id": 1, "keypoints": ["a", "b"]},
        {"id": 2, "keypoints": ["a", "b", "c"]},
    ]
    with pytest.raises(ValueError, match="same keypoints"):
        keypoint_helpers.get_coco_num_keypoints(categories, [1, 2])


def test_bbox_from_keypoints__labeled_keypoints() -> None:
    bbox = keypoint_helpers.bbox_from_keypoints(
        keypoints_xy=[[0.2, 0.4], [0.6, 0.8], [0.0, 0.0]],
        visibility=[2, 1, 0],
    )
    assert bbox == pytest.approx([0.4, 0.6, 0.4, 0.4])


def test_bbox_from_keypoints__no_labeled_keypoints() -> None:
    assert (
        keypoint_helpers.bbox_from_keypoints(
            keypoints_xy=[[0.0, 0.0], [0.0, 0.0]], visibility=[0, 0]
        )
        is None
    )


@pytest.mark.parametrize(
    ("keypoints_xy", "visibility"),
    [
        ([[0.2, 0.4], [0.0, 0.0]], [2, 0]),
        ([[0.2, 0.4], [0.2, 0.8]], [2, 2]),
        ([[0.2, 0.4], [0.6, 0.4]], [2, 1]),
    ],
)
def test_bbox_from_keypoints__no_area(
    keypoints_xy: List[List[float]], visibility: List[int]
) -> None:
    assert (
        keypoint_helpers.bbox_from_keypoints(
            keypoints_xy=keypoints_xy, visibility=visibility
        )
        is None
    )


def test_resolve_bbox__bbox_with_area() -> None:
    bbox = keypoint_helpers.resolve_bbox(
        bbox=[0.5, 0.5, 0.2, 0.2],
        keypoints_xy=[[0.2, 0.4], [0.6, 0.8]],
        visibility=[2, 2],
    )
    assert bbox == [0.5, 0.5, 0.2, 0.2]


@pytest.mark.parametrize("bbox", [None, [0.5, 0.5, 0.0, 0.2]])
def test_resolve_bbox__from_keypoints(bbox: Optional[List[float]]) -> None:
    resolved = keypoint_helpers.resolve_bbox(
        bbox=bbox, keypoints_xy=[[0.2, 0.4], [0.6, 0.8]], visibility=[2, 1]
    )
    assert resolved == pytest.approx([0.4, 0.6, 0.4, 0.4])


def test_resolve_bbox__no_area() -> None:
    assert (
        keypoint_helpers.resolve_bbox(
            bbox=[0.5, 0.5, 0.0, 0.0], keypoints_xy=[[0.2, 0.4]], visibility=[2]
        )
        is None
    )


@pytest.mark.parametrize(
    "area, expected", [(0.03, 0.03), (0.0, 0.0424), (None, 0.0424)]
)
def test_resolve_area(area: Optional[float], expected: float) -> None:
    resolved = keypoint_helpers.resolve_area(area=area, bbox=[0.5, 0.5, 0.2, 0.4])
    assert resolved == pytest.approx(expected)
