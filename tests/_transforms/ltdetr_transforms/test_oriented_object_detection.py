#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

import pickle
from typing import Any

import cv2
import numpy as np
import pytest
import torch

from lightly_train._task_models.ltdetr_oriented_object_detection.transforms import (
    LTDETROrientedObjectDetectionMixUpArgs,
    LTDETROrientedObjectDetectionMosaicArgs,
    LTDETROrientedObjectDetectionRandomFlipArgs,
    LTDETROrientedObjectDetectionRandomIoUCropArgs,
    LTDETROrientedObjectDetectionRandomZoomOutArgs,
    LTDETROrientedObjectDetectionTrainTransform,
    LTDETROrientedObjectDetectionTrainTransformArgs,
    LTDETROrientedObjectDetectionValTransform,
    LTDETROrientedObjectDetectionValTransformArgs,
)
from lightly_train._transforms.ltdetr_transforms.oriented_object_detection import (
    LTDETROrientedObjectDetectionCollateFunction,
    LTDETROrientedObjectDetectionTransformInput,
)
from lightly_train._transforms.transform import (
    NormalizeArgs,
    RandomRotate90Args,
    RandomRotationArgs,
)
from lightly_train.types import OrientedObjectDetectionDatasetItem

_COLORS = [(255, 0, 0), (0, 255, 0), (0, 0, 255)]
# (x_center, y_center, w, h, angle in degrees) in an image with height 240, width 400.
_BOXES = [(90, 70, 100, 30, 30), (290, 80, 80, 50, 120), (200, 180, 120, 20, 0)]


def _train_args(**kwargs: Any) -> LTDETROrientedObjectDetectionTrainTransformArgs:
    args: dict[str, Any] = dict(
        photometric_distort=None,
        random_zoom_out=None,
        random_iou_crop=None,
        random_flip=None,
        mosaic=None,
        mixup=None,
        normalize=None,
        resize=None,
        image_size=(320, 320),
    )
    args.update(kwargs)
    transform_args = LTDETROrientedObjectDetectionTrainTransformArgs(**args)
    transform_args.resolve_auto(model_init_args={})
    return transform_args


def _input(
    boxes: list[tuple[int, int, int, int, int]], dtype: type[Any] = np.uint8
) -> LTDETROrientedObjectDetectionTransformInput:
    """Returns an image with one filled rectangle per box.

    Float images are in [0, 1], like decoded 16-bit images.
    """
    height, width = 240, 400
    image = np.zeros((height, width, 3), dtype=np.uint8)
    corners = np.zeros((len(boxes), 4, 2), dtype=np.float64)
    for i, (cx, cy, w, h, angle) in enumerate(boxes):
        corners[i] = cv2.boxPoints(((cx, cy), (w, h), angle))
        image[_get_mask(corners[i], height=height, width=width)] = _COLORS[i]
    return {
        "image": image if dtype == np.uint8 else (image / 255).astype(dtype),
        "corners": corners / [width, height],
        "class_labels": np.arange(len(boxes), dtype=np.int64),
    }


def _get_mask(corners: np.ndarray, height: int, width: int) -> np.ndarray:
    """Returns a mask of the pixels with their center inside of the box."""
    xs, ys = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    pixels = np.stack([xs, ys], axis=-1)
    edges = np.roll(corners, -1, axis=0) - corners
    offsets = pixels[:, :, None] - corners
    cross = edges[:, 0] * offsets[..., 1] - edges[:, 1] * offsets[..., 0]
    mask: np.ndarray = (cross >= 0).all(axis=-1) | (cross <= 0).all(axis=-1)
    return mask


def _get_corners(bbox: np.ndarray) -> np.ndarray:
    cx, cy, w, h, angle = bbox.tolist()
    return np.array(cv2.boxPoints(((cx, cy), (w, h), np.rad2deg(angle))))


def _item(
    bboxes: list[list[float]], size: tuple[int, int] = (32, 64), value: float = 0.0
) -> OrientedObjectDetectionDatasetItem:
    return {
        "image_path": "image.png",
        "image": np.full((*size, 3), value, dtype=np.float32),
        "bboxes": np.array(bboxes, dtype=np.float64).reshape(-1, 5),
        "classes": np.arange(len(bboxes), dtype=np.int64),
        "original_size": (64, 32),
    }


class TestLTDETROrientedObjectDetectionTransform:
    @pytest.mark.parametrize("dtype", [np.uint8, np.float32])
    @pytest.mark.parametrize(
        "kwargs, min_iou",
        [
            ({}, 0.99),
            (
                {
                    "random_flip": LTDETROrientedObjectDetectionRandomFlipArgs(
                        horizontal_prob=1.0, vertical_prob=0.0
                    )
                },
                0.99,
            ),
            (
                {
                    "random_flip": LTDETROrientedObjectDetectionRandomFlipArgs(
                        horizontal_prob=1.0, vertical_prob=1.0
                    )
                },
                0.99,
            ),
            ({"random_rotate_90": RandomRotate90Args(prob=1.0)}, 0.99),
            ({"random_rotate": RandomRotationArgs(prob=1.0, degrees=30)}, 0.9),
            (
                {
                    "random_zoom_out": LTDETROrientedObjectDetectionRandomZoomOutArgs(
                        prob=1.0, side_range=(1.5, 2.0), step_start=0, step_stop=None
                    )
                },
                0.99,
            ),
            (
                {
                    "random_iou_crop": LTDETROrientedObjectDetectionRandomIoUCropArgs(
                        prob=1.0, step_start=0, step_stop=None
                    )
                },
                0.99,
            ),
        ],
    )
    def test___call____boxes_follow_image(
        self, kwargs: dict[str, Any], min_iou: float, dtype: type[Any]
    ) -> None:
        transform = LTDETROrientedObjectDetectionTrainTransform(_train_args(**kwargs))
        num_compared = 0
        for _ in range(5):
            output = transform(_input(_BOXES, dtype=dtype))

            image = output["image"]
            assert image.dtype == np.float32
            assert output["bboxes"].shape == (len(output["class_labels"]), 5)
            for bbox, label in zip(output["bboxes"], output["class_labels"]):
                # Some albumentations versions mirror the image outside of its border.
                area = _get_mask(
                    _get_corners(bbox + [0, 0, 20, 20, 0]), *image.shape[:2]
                )
                expected = (image[..., label] > 0.5) & area
                mask = _get_mask(_get_corners(bbox), *image.shape[:2])
                # The IoU is not reliable if most of the box is outside of the image.
                if mask.sum() < 200:
                    continue
                num_compared += 1
                iou = (mask & expected).sum() / (mask | expected).sum()
                assert iou > min_iou
        assert num_compared > 0

    @pytest.mark.parametrize("size", [(480, 480), (320, 640), (640, 320)])
    def test___call____iou_crop_and_resize_keeps_shape(
        self, size: tuple[int, int]
    ) -> None:
        transform = LTDETROrientedObjectDetectionTrainTransform(
            _train_args(
                image_size=size,
                resize={"height": size[0], "width": size[1]},
                random_iou_crop=LTDETROrientedObjectDetectionRandomIoUCropArgs(
                    prob=1.0, sampler_options=[0.0], step_start=0, step_stop=None
                ),
            )
        )
        num_compared = 0
        for _ in range(20):
            output = transform(_input(_BOXES))

            image = output["image"]
            assert image.shape == (*size, 3)
            for bbox, label in zip(output["bboxes"], output["class_labels"]):
                _, _, w, h, angle = _BOXES[label]
                _, _, out_w, out_h, out_angle = bbox
                if out_w < out_h:
                    out_w, out_h, out_angle = out_h, out_w, out_angle + np.pi / 2
                # Crop sizes are rounded to pixels.
                assert out_w / out_h == pytest.approx(w / h, rel=0.05)
                angle_diff = (np.rad2deg(out_angle) - angle + 90) % 180 - 90
                assert abs(angle_diff) < 1.5

                mask = _get_mask(_get_corners(bbox), *image.shape[:2])
                # The IoU is not reliable if only a small part is inside of the image.
                if mask.sum() < 4000:
                    continue
                num_compared += 1
                expected = image[..., label] > 0.5
                assert (mask & expected).sum() / (mask | expected).sum() > 0.95
        assert num_compared > 0

    @pytest.mark.parametrize("size", [(480, 800), (720, 400)])
    def test___call____flip_and_resize_is_exact(self, size: tuple[int, int]) -> None:
        height, width = size
        transform = LTDETROrientedObjectDetectionTrainTransform(
            _train_args(
                image_size=size,
                resize={"height": height, "width": width},
                random_flip=LTDETROrientedObjectDetectionRandomFlipArgs(
                    horizontal_prob=1.0
                ),
            )
        )

        output = transform(_input([(90, 70, 100, 30, 0)]))

        scale_x, scale_y = width / 400, height / 240
        expected = [310 * scale_x, 70 * scale_y, 100 * scale_x, 30 * scale_y, 0.0]
        np.testing.assert_allclose(output["bboxes"], [expected], atol=1e-3)

    @pytest.mark.parametrize("dtype", [np.uint8, np.float32])
    @pytest.mark.parametrize(
        "rotation_range, translation_range, scaling_range",
        [(0.0, (0.0, 0.0), (1.0, 1.0)), (10.0, (0.1, 0.1), (0.8, 1.2))],
    )
    def test___call____mosaic(
        self,
        rotation_range: float,
        translation_range: tuple[float, float],
        scaling_range: tuple[float, float],
        dtype: type[Any],
    ) -> None:
        transform = LTDETROrientedObjectDetectionTrainTransform(
            _train_args(
                resize={"height": 480, "width": 800},
                mosaic=LTDETROrientedObjectDetectionMosaicArgs(
                    prob=1.0,
                    output_size=240,
                    rotation_range=rotation_range,
                    translation_range=translation_range,
                    scaling_range=scaling_range,
                    step_start=0,
                    step_stop=None,
                ),
            )
        )
        for _ in range(5):
            output = transform(_input(_BOXES, dtype=dtype))

            image = output["image"]
            for label in range(len(_BOXES)):
                bboxes = output["bboxes"][output["class_labels"] == label]
                mask = np.zeros(image.shape[:2], dtype=np.bool_)
                for bbox in bboxes:
                    mask |= _get_mask(_get_corners(bbox), *image.shape[:2])
                expected = image[..., label] > 0.5
                iou = (mask & expected).sum() / (mask | expected).sum()
                assert iou > 0.9

    def test___call____mosaic_drops_boxes_centered_outside(self) -> None:
        transform = LTDETROrientedObjectDetectionTrainTransform(
            _train_args(
                mosaic=LTDETROrientedObjectDetectionMosaicArgs(
                    prob=1.0,
                    output_size=240,
                    translation_range=(0.0, 0.0),
                    scaling_range=(1.0, 1.0),
                    step_start=0,
                    step_stop=None,
                )
            )
        )

        output = transform(_input([(410, 70, 100, 30, 0), (200, 180, 120, 20, 0)]))

        assert output["class_labels"].tolist() == [1, 1, 1, 1]

    def test___call____zoom_out_drops_boxes_centered_outside(self) -> None:
        transform = LTDETROrientedObjectDetectionTrainTransform(
            _train_args(
                random_zoom_out=LTDETROrientedObjectDetectionRandomZoomOutArgs(
                    prob=1.0, side_range=(1.5, 2.0), step_start=0, step_stop=None
                )
            )
        )

        for _ in range(5):
            output = transform(_input([(410, 70, 100, 30, 0), (200, 180, 120, 20, 0)]))

            assert output["class_labels"].tolist() == [1]

    def test___call____keeps_size_of_cut_boxes(self) -> None:
        transform = LTDETROrientedObjectDetectionTrainTransform(_train_args())

        output = transform(_input([(390, 70, 100, 30, 0)]))

        np.testing.assert_allclose(output["bboxes"], [[390, 70, 100, 30, 0]], atol=1e-3)

    def test___call____no_boxes(self) -> None:
        transform = LTDETROrientedObjectDetectionTrainTransform(
            _train_args(
                resize={"height": 64, "width": 64},
                mosaic=LTDETROrientedObjectDetectionMosaicArgs(
                    prob=0.5, output_size=64, step_start=0, step_stop=None
                ),
                random_iou_crop=LTDETROrientedObjectDetectionRandomIoUCropArgs(
                    step_start=0, step_stop=None
                ),
            )
        )
        for _ in range(5):
            output = transform(_input([]))

            assert output["image"].shape == (64, 64, 3)
            assert output["bboxes"].shape == (0, 5)
            assert output["class_labels"].shape == (0,)

    def test___call____val(self) -> None:
        transform_args = LTDETROrientedObjectDetectionValTransformArgs()
        transform_args.resolve_auto(model_init_args={"patch_size": 16})
        transform = LTDETROrientedObjectDetectionValTransform(transform_args)

        # The second box is centered outside of the image.
        output = transform(_input([(90, 70, 100, 30, 30), (410, 70, 100, 30, 0)]))

        assert output["image"].shape == (1024, 1024, 3)
        assert output["class_labels"].tolist() == [0, 1]

    @pytest.mark.parametrize(
        "model_name, expected",
        [
            (
                "dinov3/vitl16-sat493m-ltdetr-obb",
                NormalizeArgs(mean=(0.430, 0.411, 0.296), std=(0.213, 0.156, 0.143)),
            ),
            ("dinov3/vits16plus-ltdetr-obb", NormalizeArgs()),
        ],
    )
    def test_resolve_auto__normalize(
        self, model_name: str, expected: NormalizeArgs
    ) -> None:
        transform_args = LTDETROrientedObjectDetectionValTransformArgs()

        transform_args.resolve_auto(model_init_args={"model_name": model_name})

        assert transform_args.normalize == expected

    def test___call____val_float32_image(self) -> None:
        transform_args = LTDETROrientedObjectDetectionValTransformArgs()
        transform_args.resolve_auto(model_init_args={"patch_size": 16})
        transform = LTDETROrientedObjectDetectionValTransform(transform_args)

        expected = transform(_input(_BOXES))
        output = transform(_input(_BOXES, dtype=np.float32))

        assert output["image"].dtype == np.float32
        # Resizing uint8 images rounds to 1 / 255 before the normalization.
        np.testing.assert_allclose(output["image"], expected["image"], atol=0.02)
        np.testing.assert_allclose(output["bboxes"], expected["bboxes"])

    @pytest.mark.parametrize("step", [0, 500])
    def test___call____default_augmentations_float32_image(self, step: int) -> None:
        transform_args = LTDETROrientedObjectDetectionTrainTransformArgs(
            image_size=(256, 256), normalize=None
        )
        transform_args.resolve_auto(model_init_args={})
        transform_args.resolve_step_schedule(
            total_steps=1000,
            num_batches_per_epoch_per_device=10,
            gradient_accumulation_steps=1,
        )
        transform = LTDETROrientedObjectDetectionTrainTransform(transform_args)
        transform.set_step(step)

        for _ in range(20):
            image = transform(_input(_BOXES, dtype=np.float32))["image"]

            assert image.dtype == np.float32
            assert image.shape == (256, 256, 3)
            assert image.min() >= 0.0
            assert 0.2 < image.max() <= 1.0 + 1e-5

    def test_set_step__default_schedule(self) -> None:
        transform_args = LTDETROrientedObjectDetectionTrainTransformArgs()
        transform_args.resolve_auto(model_init_args={"patch_size": 16})
        transform_args.resolve_step_schedule(
            total_steps=1000,
            num_batches_per_epoch_per_device=10,
            gradient_accumulation_steps=1,
        )
        assert transform_args.mosaic is not None
        assert transform_args.mosaic.output_size == 1024

        transform = LTDETROrientedObjectDetectionTrainTransform(transform_args)

        assert transform.uses_step_dependent_worker_state()
        assert not transform.requires_dataloader_reinitialization()
        transform.set_step(500)
        assert transform.requires_dataloader_reinitialization()
        transform.mark_dataloader_as_reinitialized()
        assert not transform.requires_dataloader_reinitialization()
        assert transform(_input(_BOXES))["image"].shape == (1024, 1024, 3)


class TestLTDETROrientedObjectDetectionCollateFunction:
    def test___call__(self) -> None:
        collate = LTDETROrientedObjectDetectionCollateFunction(
            split="train", transform_args=_train_args()
        )

        batch = collate([_item([[10, 20, 8, 4, 0.5], [30, 20, 8, 4, 0.5]]), _item([])])

        assert batch["image"].shape == (2, 3, 32, 64)
        assert batch["bboxes"][0].dtype == torch.float32
        assert [tuple(bboxes.shape) for bboxes in batch["bboxes"]] == [(2, 5), (0, 5)]
        assert [classes.tolist() for classes in batch["classes"]] == [[0, 1], []]
        assert batch["original_size"] == [(64, 32), (64, 32)]

    def test___call____pickled(self) -> None:
        # Dataloader workers receive a pickled copy.
        collate = pickle.loads(
            pickle.dumps(
                LTDETROrientedObjectDetectionCollateFunction(
                    split="train", transform_args=_train_args()
                )
            )
        )

        assert len(collate([_item([])])["bboxes"]) == 1

    @pytest.mark.parametrize("split, expected", [("train", [0]), ("val", [0, 1, 2])])
    def test___call____invalid_boxes(self, split: Any, expected: list[int]) -> None:
        collate = LTDETROrientedObjectDetectionCollateFunction(
            split=split, transform_args=_train_args()
        )
        # Valid, centered outside of the image, and too small.
        bboxes = [[60, 20, 20, 4, 0.5], [66, 20, 20, 4, 0.5], [30, 20, 8, 0.5, 0.5]]

        batch = collate([_item(bboxes)])

        assert batch["classes"][0].tolist() == expected

    def test___call____mixup(self) -> None:
        collate = LTDETROrientedObjectDetectionCollateFunction(
            split="train",
            transform_args=_train_args(
                mixup=LTDETROrientedObjectDetectionMixUpArgs(
                    prob=1.0, step_start=5, step_stop=10
                )
            ),
        )
        items = [
            _item([[10, 20, 8, 4, 0.5]], value=0.0),
            _item([[30, 20, 8, 4, 1.5], [40, 20, 8, 4, 1.5]], value=1.0),
        ]
        assert collate.uses_step_dependent_worker_state()
        assert [len(bboxes) for bboxes in collate(items)["bboxes"]] == [1, 2]

        collate.set_step(5)
        assert collate.requires_dataloader_reinitialization()
        batch = collate(items)

        assert [len(bboxes) for bboxes in batch["bboxes"]] == [3, 3]
        assert 0.4 < batch["image"][0].mean() < 0.6
