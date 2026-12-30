#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

import dataclasses
import math
import random
from typing import Any, TypedDict

import numpy as np
import torch
from numpy.typing import NDArray
from PIL import Image
from torchvision.transforms import InterpolationMode
from torchvision.transforms.v2 import functional as transforms_functional
from typing_extensions import TypeAlias

from lightly_train._transforms.keypoint_labels import KeypointLabels
from lightly_train.types import (
    NDArrayBBoxes,
    NDArrayBinaryMasksInt,
    NDArrayClasses,
    NDArrayImage,
    NDArrayKeypoints,
)

NDArrayXYXYBBoxes: TypeAlias = NDArray[np.float64]


class _MosaicCacheItem(TypedDict):
    img: NDArrayImage
    boxes: NDArrayXYXYBBoxes
    labels: NDArrayClasses
    masks: NDArrayBinaryMasksInt
    keypoint_labels: KeypointLabels | None


class MosaicTransform:
    """Mosaic augmentation that combines 4 images into a 2x2 grid with post-mosaic
    affine transform. Uses an internal cache to avoid loading extra images.

    Replicates the mosaic behavior from LT-DETR.

    Input/output format:
        - image: supported numpy image array (H, W, 3) with dtype uint8 or float32
        - bboxes: numpy array (N, 4) in YOLO normalized format (cx, cy, w, h)
        - class_labels: numpy array (N,) of int class labels
        - keypoint_labels: optional labels of the N instances
    """

    def __init__(
        self,
        output_size: int,
        max_size: int | None,
        rotation_range: float,
        translation_range: tuple[float, float],
        scaling_range: tuple[float, float],
        fill_value: int,
        max_cached_images: int,
        random_pop: bool,
    ) -> None:
        self.output_size = output_size
        self.max_size = max_size
        # NOTE: Torchvision clips transformed boxes to the canvas but keeps
        # degenerate boxes after clipping. We preserve that behavior here.
        self.rotation_range = rotation_range
        self.translation_range = translation_range
        self.scaling_range = scaling_range
        self.fill_value = fill_value
        self._mosaic_cache: list[_MosaicCacheItem] = []
        self.max_cached_images = max_cached_images
        self.random_pop = random_pop

    def __call__(
        self,
        image: NDArrayImage,
        bboxes: NDArrayBBoxes,
        class_labels: NDArrayClasses,
        binary_masks: NDArrayBinaryMasksInt | None = None,
        keypoint_labels: KeypointLabels | None = None,
    ) -> tuple[
        NDArrayImage,
        NDArrayBBoxes,
        NDArrayClasses,
        NDArrayBinaryMasksInt | None,
        KeypointLabels | None,
    ]:
        # When no masks are supplied (e.g. object detection) the mask steps are
        # skipped entirely and the returned masks are None, preserving the
        # original image/bbox/label behavior.
        with_masks = binary_masks is not None

        h, w = image.shape[:2]

        # Convert YOLO normalized (cx, cy, bw, bh) -> xyxy absolute.
        boxes_xyxy = _yolo_to_xyxy(bboxes, w, h)
        resized_img, resized_boxes = _resize_image_and_boxes(
            image=image,
            boxes=boxes_xyxy,
            output_size=self.output_size,
            max_size=self.max_size,
        )
        resized_labels = class_labels.copy()
        # Resize masks to the exact resized-image dimensions so they stay
        # pixel-aligned with the image and boxes.
        new_height, new_width = resized_img.shape[:2]
        resized_masks = (
            _resize_masks(binary_masks, new_height, new_width)
            if binary_masks is not None
            else _empty_masks(new_height, new_width)
        )
        if keypoint_labels is not None:
            # Keypoints outside of their image would land on a neighboring image.
            keypoint_labels = keypoint_labels.unlabel_outside()

        # Cache management (matching LT-DETR load_samples_from_cache).
        self._mosaic_cache.append(
            {
                "img": resized_img,
                "boxes": resized_boxes,
                "labels": resized_labels,
                "masks": resized_masks,
                "keypoint_labels": keypoint_labels,
            }
        )
        if len(self._mosaic_cache) > self.max_cached_images:
            if self.random_pop:
                # Evict random index excluding the last (just appended).
                evict_idx = random.randint(0, len(self._mosaic_cache) - 2)
            else:
                evict_idx = 0
            self._mosaic_cache.pop(evict_idx)

        # NOTE: LT-DETR always creates a mosaic even when the cache has fewer
        # than 4 unique images, sampling with replacement. Early calls will
        # produce mosaics of mostly duplicate images.
        # Sample 3 from cache (may include duplicates).
        sampled_indices = random.choices(range(len(self._mosaic_cache)), k=3)
        samples: list[_MosaicCacheItem] = [
            {
                "img": resized_img,
                "boxes": resized_boxes,
                "labels": resized_labels,
                "masks": resized_masks,
                "keypoint_labels": keypoint_labels,
            }
        ]
        for idx in sampled_indices:
            samples.append(self._mosaic_cache[idx])

        # Mosaic assembly (matching LT-DETR create_mosaic_from_cache).
        max_h = max(s["img"].shape[0] for s in samples)
        max_w = max(s["img"].shape[1] for s in samples)

        canvas = np.zeros((2 * max_h, 2 * max_w, 3), dtype=resized_img.dtype)

        offsets = [
            (0, 0),
            (max_w, 0),
            (0, max_h),
            (max_w, max_h),
        ]

        total_boxes = sum(sample["boxes"].shape[0] for sample in samples)
        mosaic_boxes = np.empty((total_boxes, 4), dtype=np.float64)
        mosaic_labels = np.empty((total_boxes,), dtype=resized_labels.dtype)
        # Masks are assembled into a single canvas-sized array kept index-aligned
        # with mosaic_boxes / mosaic_labels via the same box_start:box_end slices.
        mosaic_masks = (
            np.zeros((total_boxes, 2 * max_h, 2 * max_w), dtype=np.uint8)
            if with_masks
            else None
        )
        box_start = 0

        for sample, (dx, dy) in zip(samples, offsets):
            sample_h, sample_w = sample["img"].shape[:2]
            canvas[dy : dy + sample_h, dx : dx + sample_w] = sample["img"]
            boxes = sample["boxes"]
            num_boxes = boxes.shape[0]
            if num_boxes == 0:
                continue

            box_end = box_start + num_boxes
            mosaic_boxes[box_start:box_end] = boxes
            mosaic_boxes[box_start:box_end, [0, 2]] += dx
            mosaic_boxes[box_start:box_end, [1, 3]] += dy
            mosaic_labels[box_start:box_end] = sample["labels"]
            if mosaic_masks is not None:
                mosaic_masks[
                    box_start:box_end, dy : dy + sample_h, dx : dx + sample_w
                ] = sample["masks"]
            box_start = box_end

        angle, translate, scale = _sample_affine_params(
            canvas_height=2 * max_h,
            canvas_width=2 * max_w,
            rotation_range=self.rotation_range,
            translation_range=self.translation_range,
            scaling_range=self.scaling_range,
        )
        out_img_np = _apply_affine_to_image(
            image=canvas,
            angle=angle,
            translate=translate,
            scale=scale,
            fill_value=self.fill_value,
        )
        out_boxes_xyxy = _apply_affine_to_boxes(
            boxes=mosaic_boxes,
            canvas_size=(2 * max_h, 2 * max_w),
            angle=angle,
            translate=translate,
            scale=scale,
        )

        # Convert xyxy absolute -> YOLO normalized.
        out_h, out_w = out_img_np.shape[:2]
        out_bboxes = _xyxy_to_yolo(out_boxes_xyxy, out_w, out_h)
        out_labels = mosaic_labels

        out_masks: NDArrayBinaryMasksInt | None = None
        if mosaic_masks is not None:
            out_masks = _apply_affine_to_masks(
                masks=mosaic_masks,
                angle=angle,
                translate=translate,
                scale=scale,
            )

        out_keypoint_labels: KeypointLabels | None = None
        if keypoint_labels is not None:
            out_keypoint_labels = _mosaic_keypoint_labels(
                samples=samples,
                offsets=offsets,
                boxes=mosaic_boxes,
                canvas_size=(2 * max_h, 2 * max_w),
                angle=angle,
                translate=translate,
                scale=scale,
            )

        return out_img_np, out_bboxes, out_labels, out_masks, out_keypoint_labels


def _sample_affine_params(
    canvas_height: int,
    canvas_width: int,
    rotation_range: float,
    translation_range: tuple[float, float],
    scaling_range: tuple[float, float],
) -> tuple[float, tuple[int, int], float]:
    angle = torch.empty(1).uniform_(-rotation_range, rotation_range).item()
    max_dx = translation_range[0] * canvas_width
    max_dy = translation_range[1] * canvas_height
    tx = int(round(torch.empty(1).uniform_(-max_dx, max_dx).item()))
    ty = int(round(torch.empty(1).uniform_(-max_dy, max_dy).item()))
    scale = torch.empty(1).uniform_(scaling_range[0], scaling_range[1]).item()
    return angle, (tx, ty), scale


def _ensure_supported_image_dtype(image: Any) -> NDArrayImage:
    if not isinstance(image, np.ndarray):
        raise ValueError(f"Expected numpy.ndarray, got {type(image)}.")
    if image.dtype == np.uint8:
        return image.astype(np.uint8, copy=False)
    if image.dtype == np.float32:
        return image.astype(np.float32, copy=False)
    raise ValueError(
        f"Unsupported image dtype {image.dtype}. Only uint8 and float32 are supported."
    )


def _resize_image_and_boxes(
    image: NDArrayImage,
    boxes: NDArrayXYXYBBoxes,
    output_size: int,
    max_size: int | None,
) -> tuple[NDArrayImage, NDArrayXYXYBBoxes]:
    height, width = image.shape[:2]
    resized_image = _resize_image_with_torchvision(
        image=image,
        output_size=output_size,
        max_size=max_size,
    )
    new_height, new_width = resized_image.shape[:2]
    if boxes.size == 0:
        return resized_image, boxes.astype(np.float64, copy=True)

    scale_factors = np.array(
        [
            new_width / width,
            new_height / height,
            new_width / width,
            new_height / height,
        ],
        dtype=np.float64,
    )
    resized_boxes = (boxes * scale_factors).astype(np.float64, copy=False)
    return resized_image, resized_boxes


def _resize_image_with_torchvision(
    image: NDArrayImage,
    output_size: int,
    max_size: int | None,
) -> NDArrayImage:
    if image.dtype == np.uint8:
        resized_image = transforms_functional.resize(
            Image.fromarray(image),
            size=[output_size],
            max_size=max_size,
            interpolation=InterpolationMode.BILINEAR,
            antialias=True,
        )
        return np.asarray(resized_image)
    if image.dtype == np.float32:
        image_tensor = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1)
        resized_image_tensor = transforms_functional.resize(
            image_tensor,
            size=[output_size],
            max_size=max_size,
            interpolation=InterpolationMode.BILINEAR,
            antialias=True,
        )
        return _ensure_supported_image_dtype(
            resized_image_tensor.permute(1, 2, 0).cpu().numpy()
        )
    raise ValueError(
        f"Unsupported image dtype {image.dtype}. Only uint8 and float32 are supported."
    )


def _empty_masks(height: int, width: int) -> NDArrayBinaryMasksInt:
    """Return an empty (0, height, width) binary mask array."""
    empty: NDArrayBinaryMasksInt = np.zeros((0, height, width), dtype=np.uint8)
    return empty


def _resize_masks(
    masks: NDArrayBinaryMasksInt,
    new_height: int,
    new_width: int,
) -> NDArrayBinaryMasksInt:
    """Resize per-instance binary masks (N, H, W) to (N, new_height, new_width).

    Uses nearest-neighbor interpolation to keep masks binary. The target size is
    the exact resized-image size so masks stay pixel-aligned with the image.
    """
    if masks.shape[0] == 0:
        return _empty_masks(new_height, new_width)

    masks_tensor = torch.from_numpy(np.ascontiguousarray(masks))
    resized_masks_tensor = transforms_functional.resize(
        masks_tensor,
        size=[new_height, new_width],
        interpolation=InterpolationMode.NEAREST,
        antialias=False,
    )
    resized_masks: NDArrayBinaryMasksInt = (
        resized_masks_tensor.cpu().numpy().astype(np.uint8, copy=False)
    )
    return resized_masks


def _apply_affine_to_image(
    image: NDArrayImage,
    angle: float,
    translate: tuple[int, int],
    scale: float,
    fill_value: int,
) -> NDArrayImage:
    if image.dtype == np.uint8:
        transformed_image = transforms_functional.affine(
            Image.fromarray(image),
            angle=angle,
            translate=list(translate),
            scale=scale,
            shear=[0.0, 0.0],
            interpolation=InterpolationMode.NEAREST,
            fill=fill_value,
            center=None,
        )
        return np.asarray(transformed_image)
    if image.dtype == np.float32:
        image_tensor = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1)
        transformed_image_tensor = transforms_functional.affine(
            image_tensor,
            angle=angle,
            translate=list(translate),
            scale=scale,
            shear=[0.0, 0.0],
            interpolation=InterpolationMode.NEAREST,
            fill=[float(fill_value)] * image.shape[2],
            center=None,
        )
        return _ensure_supported_image_dtype(
            transformed_image_tensor.permute(1, 2, 0).cpu().numpy()
        )
    raise ValueError(
        f"Unsupported image dtype {image.dtype}. Only uint8 and float32 are supported."
    )


def _apply_affine_to_boxes(
    boxes: NDArrayXYXYBBoxes,
    canvas_size: tuple[int, int],
    angle: float,
    translate: tuple[int, int],
    scale: float,
) -> NDArrayXYXYBBoxes:
    if boxes.size == 0:
        return boxes.astype(np.float64, copy=True)

    canvas_height, canvas_width = canvas_size
    corners = boxes[:, [[0, 1], [2, 1], [2, 3], [0, 3]]].reshape(-1, 2)
    transformed_points = _apply_affine_to_points(
        points=corners,
        canvas_size=canvas_size,
        angle=angle,
        translate=translate,
        scale=scale,
    ).reshape(-1, 4, 2)

    out_bbox_mins = np.min(transformed_points, axis=1)
    out_bbox_maxs = np.max(transformed_points, axis=1)
    transformed_boxes = np.concatenate([out_bbox_mins, out_bbox_maxs], axis=1)
    transformed_boxes[:, [0, 2]] = np.clip(
        transformed_boxes[:, [0, 2]], a_min=0.0, a_max=canvas_width
    )
    transformed_boxes[:, [1, 3]] = np.clip(
        transformed_boxes[:, [1, 3]], a_min=0.0, a_max=canvas_height
    )
    transformed_boxes_float64: NDArrayXYXYBBoxes = transformed_boxes.astype(
        np.float64, copy=False
    )
    return transformed_boxes_float64


def _apply_affine_to_points(
    points: NDArray[np.float64],
    canvas_size: tuple[int, int],
    angle: float,
    translate: tuple[int, int],
    scale: float,
) -> NDArray[np.float64]:
    """Transforms absolute (x, y) points with shape (N, 2)."""
    canvas_height, canvas_width = canvas_size
    affine_matrix = (
        np.array(
            _get_affine_matrix(
                center=(canvas_width * 0.5, canvas_height * 0.5),
                angle=angle,
                translate=translate,
                scale=scale,
                inverted=False,
            ),
            dtype=np.float64,
        )
        .reshape(2, 3)
        .T
    )

    homogeneous_points = np.concatenate(
        [points, np.ones((points.shape[0], 1), dtype=np.float64)], axis=1
    )
    transformed_points: NDArray[np.float64] = homogeneous_points @ affine_matrix
    return transformed_points


def _mosaic_keypoint_labels(
    samples: list[_MosaicCacheItem],
    offsets: list[tuple[int, int]],
    boxes: NDArrayXYXYBBoxes,
    canvas_size: tuple[int, int],
    angle: float,
    translate: tuple[int, int],
    scale: float,
) -> KeypointLabels:
    """Moves the keypoints of all samples to their position in the mosaic."""
    canvas_scale = np.array([canvas_size[1], canvas_size[0]], dtype=np.float64)
    labels = []
    for sample, offset in zip(samples, offsets):
        sample_labels = sample["keypoint_labels"]
        assert sample_labels is not None
        height, width = sample["img"].shape[:2]
        keypoints: NDArrayKeypoints = (
            sample_labels.keypoints * [width, height] + offset
        ) / canvas_scale
        labels.append(dataclasses.replace(sample_labels, keypoints=keypoints))
    mosaic_labels = KeypointLabels.concatenate(labels)

    keypoints = mosaic_labels.keypoints
    transformed_keypoints = _apply_affine_to_points(
        points=(keypoints * canvas_scale).reshape(-1, 2),
        canvas_size=canvas_size,
        angle=angle,
        translate=translate,
        scale=scale,
    ).reshape(keypoints.shape)
    cos, sin = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    return mosaic_labels.move(transformed_keypoints / canvas_scale).correct_area_ratios(
        bbox_sizes=boxes[:, 2:] - boxes[:, :2],
        matrix=scale * np.array([[cos, -sin], [sin, cos]]),
    )


def _apply_affine_to_masks(
    masks: NDArrayBinaryMasksInt,
    angle: float,
    translate: tuple[int, int],
    scale: float,
) -> NDArrayBinaryMasksInt:
    """Apply the post-mosaic affine transform to per-instance binary masks.

    Mirrors _apply_affine_to_image but uses nearest-neighbor interpolation and a
    zero fill to keep masks binary. Out-of-canvas regions become 0; no clipping
    is needed.
    """
    if masks.shape[0] == 0:
        return masks.astype(np.uint8, copy=True)

    masks_tensor = torch.from_numpy(np.ascontiguousarray(masks))
    transformed_masks_tensor = transforms_functional.affine(
        masks_tensor,
        angle=angle,
        translate=list(translate),
        scale=scale,
        shear=[0.0, 0.0],
        interpolation=InterpolationMode.NEAREST,
        fill=0,
        center=None,
    )
    transformed_masks: NDArrayBinaryMasksInt = (
        transformed_masks_tensor.cpu().numpy().astype(np.uint8, copy=False)
    )
    return transformed_masks


def _get_affine_matrix(
    center: tuple[float, float],
    angle: float,
    translate: tuple[int, int],
    scale: float,
    inverted: bool,
) -> list[float]:
    """Return a Pillow-compatible affine matrix matching torchvision geometry."""
    rot = math.radians(angle)
    sx = 0.0
    sy = 0.0

    cx, cy = center
    tx, ty = translate

    a = math.cos(rot - sy) / math.cos(sy)
    b = -math.cos(rot - sy) * math.tan(sx) / math.cos(sy) - math.sin(rot)
    c = math.sin(rot - sy) / math.cos(sy)
    d = -math.sin(rot - sy) * math.tan(sx) / math.cos(sy) + math.cos(rot)

    if inverted:
        matrix = [d, -b, 0.0, -c, a, 0.0]
        matrix = [value / scale for value in matrix]
        matrix[2] += matrix[0] * (-cx - tx) + matrix[1] * (-cy - ty)
        matrix[5] += matrix[3] * (-cx - tx) + matrix[4] * (-cy - ty)
        matrix[2] += cx
        matrix[5] += cy
    else:
        matrix = [a, b, 0.0, c, d, 0.0]
        matrix = [value * scale for value in matrix]
        matrix[2] += matrix[0] * (-cx) + matrix[1] * (-cy)
        matrix[5] += matrix[3] * (-cx) + matrix[4] * (-cy)
        matrix[2] += cx + tx
        matrix[5] += cy + ty

    return matrix


def _yolo_to_xyxy(bboxes: NDArrayBBoxes, w: int, h: int) -> NDArrayXYXYBBoxes:
    """Convert YOLO normalized (cx, cy, bw, bh) to xyxy absolute coordinates."""
    if len(bboxes) == 0:
        return np.zeros((0, 4), dtype=np.float64)
    bboxes_t = bboxes.astype(np.float64, copy=False)
    cx, cy, bw, bh = bboxes_t[:, 0], bboxes_t[:, 1], bboxes_t[:, 2], bboxes_t[:, 3]
    x1 = (cx - bw / 2) * w
    y1 = (cy - bh / 2) * h
    x2 = (cx + bw / 2) * w
    y2 = (cy + bh / 2) * h
    boxes_xyxy: NDArrayXYXYBBoxes = np.stack([x1, y1, x2, y2], axis=1).astype(
        np.float64, copy=False
    )
    return boxes_xyxy


def _xyxy_to_yolo(boxes: NDArrayXYXYBBoxes, w: int, h: int) -> NDArrayBBoxes:
    """Convert xyxy absolute coordinates to YOLO normalized (cx, cy, bw, bh)."""
    if boxes.size == 0:
        return np.zeros((0, 4), dtype=np.float64)
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    cx = (x1 + x2) / 2 / w
    cy = (y1 + y2) / 2 / h
    bw = (x2 - x1) / w
    bh = (y2 - y1) / h
    boxes_yolo: NDArrayBBoxes = np.stack([cx, cy, bw, bh], axis=1).astype(
        np.float64, copy=False
    )
    return boxes_yolo
