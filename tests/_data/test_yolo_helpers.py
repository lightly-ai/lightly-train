#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

import numpy as np
import pytest

from lightly_train._data import yolo_helpers


def test_binary_mask_from_polygon() -> None:
    poly = np.array([0.1, 0.1, 0.1, 0.5, 0.5, 0.5, 0.5, 0.3, 0.3, 0.3, 0.3, 0.1])
    mask = yolo_helpers.binary_mask_from_polygon(polygons=[poly], height=10, width=10)
    expected = np.array(
        [
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 1, 1, 1, 0, 0, 0, 0, 0, 0],
            [0, 1, 1, 1, 0, 0, 0, 0, 0, 0],
            [0, 1, 1, 1, 1, 1, 0, 0, 0, 0],
            [0, 1, 1, 1, 1, 1, 0, 0, 0, 0],
            [0, 1, 1, 1, 1, 1, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        ],
        dtype=np.bool_,
    )
    assert np.all(mask == expected)


def test_binary_mask_from_polygon__multiple() -> None:
    poly1 = np.array([0.0, 0.0, 0.0, 0.3, 0.3, 0.3])
    poly2 = np.array([0.5, 0.5, 0.5, 0.8, 0.8, 0.8])
    mask = yolo_helpers.binary_mask_from_polygon(
        polygons=[poly1, poly2], height=10, width=10
    )
    expected = np.array(
        [
            [1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [1, 1, 0, 0, 0, 0, 0, 0, 0, 0],
            [1, 1, 1, 0, 0, 0, 0, 0, 0, 0],
            [1, 1, 1, 1, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 1, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 1, 1, 0, 0, 0],
            [0, 0, 0, 0, 0, 1, 1, 1, 0, 0],
            [0, 0, 0, 0, 0, 1, 1, 1, 1, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        ],
        dtype=np.bool_,
    )
    assert np.all(mask == expected)


def test_split_yolo_polygon__single_segment() -> None:
    """A simple polygon without a closing delimiter stays as one segment."""
    polygon = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    result = yolo_helpers.split_yolo_polygon(polygon)
    assert result == [[0.1, 0.2, 0.3, 0.4, 0.5, 0.6]]


def test_split_yolo_polygon__two_segments() -> None:
    """Two disconnected polygons separated by a repeated first-point delimiter."""
    # First polygon: triangle (0.1,0.1)-(0.2,0.1)-(0.2,0.2), closed by repeating
    # first point. Second polygon: triangle (0.5,0.5)-(0.6,0.5)-(0.6,0.6).
    polygon = [
        0.1,
        0.1,
        0.2,
        0.1,
        0.2,
        0.2,
        0.1,
        0.1,  # first, closed
        0.5,
        0.5,
        0.6,
        0.5,
        0.6,
        0.6,  # second, unclosed
    ]
    result = yolo_helpers.split_yolo_polygon(polygon)
    assert len(result) == 2
    # First segment includes closing point.
    assert result[0] == [0.1, 0.1, 0.2, 0.1, 0.2, 0.2, 0.1, 0.1]
    # Second segment is the remaining triangle.
    assert result[1] == [0.5, 0.5, 0.6, 0.5, 0.6, 0.6]


def test_split_yolo_polygon__too_few_points() -> None:
    """A polygon with fewer than 3 points is returned as-is (fallback)."""
    polygon = [0.1, 0.2, 0.3, 0.4]
    result = yolo_helpers.split_yolo_polygon(polygon)
    assert result == [polygon]


def test_oriented_bbox_from_corners__axis_aligned() -> None:
    """Test conversion of an axis-aligned rectangle."""
    # Rectangle from (0.25, 0.25) to (0.75, 0.75) - a square
    corners = np.array([[0.25, 0.25, 0.75, 0.25, 0.75, 0.75, 0.25, 0.75]])
    result = yolo_helpers.oriented_bbox_from_corners(corners)

    # Centroid should be at (0.5, 0.5)
    assert np.isclose(result[0, 0], 0.5)
    assert np.isclose(result[0, 1], 0.5)
    # Width and height should be 0.5
    assert np.isclose(result[0, 2], 0.5)
    assert np.isclose(result[0, 3], 0.5)
    # Angle should be approximately 0 for axis-aligned
    angle = abs(result[0, 4])
    assert np.isclose(angle, 0.0, atol=1e-6)


def test_oriented_bbox_from_corners__rotated() -> None:
    """Test conversion of a rotated rectangle."""
    # A 45-degree rotated square
    corners = np.array(
        [
            [
                0.5,
                0.3,  # top
                0.7,
                0.5,  # right
                0.5,
                0.7,  # bottom
                0.3,
                0.5,
            ]  # left
        ]
    )
    result = yolo_helpers.oriented_bbox_from_corners(corners)

    # asserting is 45deg
    x1, y1, x2, y2 = corners[0, [0, 1, 2, 3]]
    delta_x = x2 - x1
    delta_y = y2 - y1
    assert np.isclose(delta_x, delta_y)

    # Centroid should be at (0.5, 0.5)
    assert np.isclose(result[0, 0], 0.5)
    assert np.isclose(result[0, 1], 0.5)
    # Width and height should be equal for a rotated square
    # (the diagonal of the square)
    assert result[0, 2] > 0
    assert result[0, 3] > 0


def test_oriented_bbox_from_corners__multiple_boxes() -> None:
    """Test conversion of multiple boxes."""
    # Two axis-aligned boxes
    corners = np.array(
        [
            [0.25, 0.25, 0.75, 0.25, 0.75, 0.75, 0.25, 0.75],  # Box 1
            [0.6, 0.6, 0.9, 0.6, 0.9, 0.9, 0.6, 0.9],  # Box 2
        ]
    )
    result = yolo_helpers.oriented_bbox_from_corners(corners)

    assert result.shape == (2, 5)
    # First box: centroid at (0.5, 0.5), size 0.5x0.5
    assert np.isclose(result[0, 0], 0.5)
    assert np.isclose(result[0, 1], 0.5)
    # Second box: centroid at (0.75, 0.75), size 0.3x0.3
    assert np.isclose(result[1, 0], 0.75)
    assert np.isclose(result[1, 1], 0.75)


def test_oriented_bbox_from_corners__empty() -> None:
    """Test with empty input."""
    corners = np.zeros((0, 8), dtype=np.float64)
    result = yolo_helpers.oriented_bbox_from_corners(corners)

    assert result.shape == (0, 5)
    assert result.dtype == np.float64


def test_oriented_bbox_from_corners__angle_bounds() -> None:
    height, width = 0.2, 0.4

    base_corners = np.array(
        [
            [-width / 2, -height / 2],
            [width / 2, -height / 2],
            [width / 2, height / 2],
            [-width / 2, height / 2],
        ]
    )

    degrees = np.linspace(0, 360, num=8, endpoint=False)

    for deg in degrees:
        angle_rad = np.deg2rad(deg)
        rotation_matrix = np.array(
            [
                [np.cos(angle_rad), -np.sin(angle_rad)],
                [np.sin(angle_rad), np.cos(angle_rad)],
            ]
        )
        rotated_corners = base_corners @ rotation_matrix.T + 0.5
        for corners_flat in [
            rotated_corners.flatten(),  # counter-clockwise
            rotated_corners[::-1].flatten(),  # clockwise
        ]:
            result = yolo_helpers.oriented_bbox_from_corners(corners_flat[None, :])
            assert result.shape == (1, 5)
            assert 0 <= result[0, 4] < np.pi
            assert np.isclose(result[0, 2], width)
            assert np.isclose(result[0, 3], height)


@pytest.mark.parametrize("degrees", [0, 30, 90, 135, 179])
@pytest.mark.parametrize("first_corner", [0, 1, 2, 3])
def test_oriented_bbox_from_corners__canonical(degrees: int, first_corner: int) -> None:
    angle = np.deg2rad(degrees)
    w_axis = np.array([np.cos(angle), np.sin(angle)]) * 80
    h_axis = np.array([-np.sin(angle), np.cos(angle)]) * 30
    corners = np.array([100, 60]) + 0.5 * np.stack(
        [-w_axis - h_axis, w_axis - h_axis, w_axis + h_axis, -w_axis + h_axis]
    )
    corners = np.roll(corners, first_corner, axis=0).reshape(1, 8)

    result = yolo_helpers.oriented_bbox_from_corners(corners)

    np.testing.assert_allclose(result[0, :4], [100, 60, 80, 30], atol=1e-3)
    # 0 and pi are the same angle.
    difference = (result[0, 4] - angle + np.pi / 2) % np.pi - np.pi / 2
    assert abs(difference) < 1e-4
    assert 0 <= result[0, 4] < np.pi


def test_oriented_bbox_from_corners__not_a_rectangle() -> None:
    corners = np.array([[0.0, 0.0, 100.0, 0.0, 90.0, 20.0, 10.0, 20.0]])

    result = yolo_helpers.oriented_bbox_from_corners(corners)

    np.testing.assert_allclose(result, [[50, 10, 100, 20, 0]], atol=1e-3)


@pytest.mark.parametrize("first_corner", [0, 1, 2, 3])
def test_oriented_bbox_from_corners__square(first_corner: int) -> None:
    corners = np.array([[50.0, 30.0], [70.0, 50.0], [50.0, 70.0], [30.0, 50.0]])
    corners = np.roll(corners, first_corner, axis=0).reshape(1, 8)

    result = yolo_helpers.oriented_bbox_from_corners(corners)

    side = np.hypot(20, 20)
    np.testing.assert_allclose(
        result, [[50, 50, side, side, np.pi / 4]], rtol=0, atol=1e-3
    )


def test_oriented_bbox_from_corners__square_rounded_labels() -> None:
    # 12 pixel square, rotated by 35.6 degrees, with labels rounded to 6 decimals.
    normalized = [0.561813, 0.302901, 0.566576, 0.306313]
    normalized += [0.563164, 0.311077, 0.558401, 0.307665]
    corners = np.array([normalized]) * 2048

    result = yolo_helpers.oriented_bbox_from_corners(corners)

    assert np.rad2deg(result[0, 4]) == pytest.approx(35.6, abs=0.1)


def test_oriented_bbox_from_corners__large_coordinates() -> None:
    # The coordinates are not representable in float32.
    x, y = 100000.003, 50000.003
    corners = np.array([[x, y, x + 20, y, x + 20, y + 10, x, y + 10]])

    result = yolo_helpers.oriented_bbox_from_corners(corners)

    np.testing.assert_allclose(result, [[x + 10, y + 5, 20, 10, 0]], rtol=0, atol=1e-4)
