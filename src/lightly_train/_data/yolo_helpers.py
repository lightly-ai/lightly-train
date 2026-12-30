#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from typing_extensions import Literal

from lightly_train.types import (
    NDArray4Corners,
    NDArrayBinaryMask,
    NDArrayOBBoxes,
    NDArrayPolygon,
)


def get_image_and_labels_dirs(
    path: Path,
    train: Path,
    val: Path,
    test: Path | None,
    mode: Literal["train", "val", "test"],
) -> tuple[Path | None, Path | None]:
    train_img_dir = path / train
    val_img_dir = path / val
    test_img_dir = path / test if test else None

    def _replace_first_images_with_labels(path: Path) -> Path:
        """Replaces only the first occurrence of 'images' with 'labels' in a Path."""
        parts = list(path.parts)
        for i, part in enumerate(parts):
            if part == "images":
                parts[i] = "labels"
                break
        return Path(*parts)

    train_label_path = _replace_first_images_with_labels(train)
    val_label_path = _replace_first_images_with_labels(val)
    test_label_path = _replace_first_images_with_labels(test) if test else None

    train_label_dir = path / train_label_path
    val_label_dir = path / val_label_path
    test_label_dir = path / test_label_path if test_label_path else None

    if mode == "train":
        return train_img_dir, train_label_dir
    elif mode == "val":
        return val_img_dir, val_label_dir
    elif mode == "test":
        return test_img_dir, test_label_dir
    else:
        raise ValueError(f"Unknown mode: {mode}")


def split_yolo_polygon(polygon: list[float]) -> list[list[float]]:
    """Split a flat YOLO polygon coordinate list into individual polygon segments.

    A single YOLO polygon line can encode multiple disconnected polygons by
    closing each sub-polygon with a repeated first point before starting the next.
    See https://github.com/ultralytics/yolov5/issues/11476#issuecomment-1537281864

    Args:
        polygon:
            Flat list of normalized [0, 1] coordinates: [x0, y0, x1, y1, ...].

    Returns:
        List of flat coordinate lists, one per sub-polygon.
    """
    points = list(zip(polygon[0::2], polygon[1::2]))
    segments: list[list[float]] = []
    current: list[tuple[float, float]] = []
    prev: tuple[float, float] | None = None
    for point in points:
        if prev == point:
            # Skip duplicate points.
            continue
        if len(current) >= 3 and current[0] == point:
            # Current point closes the polygon; start a new one.
            current.append(point)
            if len(current) >= 4:
                segments.append([c for pt in current for c in pt])
            current = []
        else:
            current.append(point)
        prev = point
    # Add the last (possibly unclosed) polygon.
    if len(current) >= 3:
        segments.append([c for pt in current for c in pt])
    return segments if segments else [polygon]


def binary_mask_from_polygon(
    polygons: list[NDArrayPolygon], height: int, width: int
) -> NDArrayBinaryMask:
    """Convert a list of polygons for a single instance to a binary mask.

    Args:
        polygons:
            List of numpy arrays, each of shape (n_points*2,) containing the
            polygon points in normalized coordinates [0, 1].
        height:
            Height of the image.
        width:
            Width of the image.

    Returns:
        Binary mask with shape (H, W) where all points inside any polygon are 1.
    """
    mask = Image.new("1", (width, height), 0)
    draw = ImageDraw.Draw(mask)
    for polygon in polygons:
        points = [(x * width, y * height) for x, y in zip(polygon[0::2], polygon[1::2])]
        if len(points) >= 3:
            draw.polygon(points, outline=1, fill=1)
    return np.array(mask, dtype=np.bool_)


def oriented_bbox_from_corners(corners: NDArray4Corners) -> NDArrayOBBoxes:
    """Convert 4-corner format to (cx, cy, w, h, angle) format.

    Fits the minimum area rectangle if the corners are not a rectangle.

    Args:
        corners:
            Array of shape (n_boxes, 8) with coordinates
            (x0, y0, x1, y1, x2, y2, x3, y3). Any corner order is supported.

    Returns:
        Array of shape (n_boxes, 5) with (cx, cy, w, h, angle) coordinates, where
        w >= h. Angle is the direction of w in radians, clockwise in the image, in the
        range [0, pi), or [0, pi/2) for squares.
    """
    points = corners.reshape(-1, 4, 2)
    # OpenCV uses float32. Centering the points keeps the precision.
    offsets = points.mean(axis=1)
    bboxes = np.zeros((len(points), 5), dtype=np.float64)
    for i, (box_points, offset) in enumerate(zip(points, offsets)):
        (cx, cy), (w, h), degrees = cv2.minAreaRect(
            (box_points - offset).astype(np.float32)
        )
        if w < h:
            w, h, degrees = h, w, degrees + 90
        # Rounded labels decide which side of a square is longer.
        period = np.pi / 2 if math.isclose(w, h, rel_tol=1e-3) else np.pi
        angle = np.deg2rad(degrees) % period
        # The modulo of a tiny negative angle is rounded to the period.
        angle = 0.0 if angle >= period else angle
        bboxes[i] = (cx + offset[0], cy + offset[1], w, h, angle)
    return bboxes
