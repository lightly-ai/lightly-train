#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pytest
import torch

from lightly_train._task_models.ltdetr_keypoint_detection.transforms import (
    LTDETRKeypointDetectionCopyBlendArgs,
    LTDETRKeypointDetectionMixUpArgs,
    LTDETRKeypointDetectionMosaicArgs,
    LTDETRKeypointDetectionRandomFlipArgs,
    LTDETRKeypointDetectionRandomIoUCropArgs,
    LTDETRKeypointDetectionRandomZoomOutArgs,
    LTDETRKeypointDetectionTrainTransform,
    LTDETRKeypointDetectionTrainTransformArgs,
    LTDETRKeypointDetectionValTransform,
    LTDETRKeypointDetectionValTransformArgs,
)
from lightly_train._transforms.ltdetr_transforms.keypoint_detection import (
    LTDETRKeypointDetectionCollateFunction,
    LTDETRKeypointDetectionTransformInput,
    LTDETRKeypointDetectionTransformOutput,
)
from lightly_train._transforms.transform import (
    RandomRotate90Args,
    RandomRotationArgs,
)
from lightly_train.types import KeypointDetectionDatasetItem

_COLORS = [(255, 0, 0), (0, 255, 0), (0, 0, 255)]


def _train_args(**kwargs: Any) -> LTDETRKeypointDetectionTrainTransformArgs:
    args: dict[str, Any] = dict(
        photometric_distort=None,
        random_zoom_out=None,
        random_flip=None,
        mosaic=None,
        mixup=None,
        copyblend=None,
        normalize=None,
        image_size=(160, 160),
    )
    args.update(kwargs)
    transform_args = LTDETRKeypointDetectionTrainTransformArgs(**args)
    transform_args.resolve_auto(model_init_args={})
    return transform_args


def _input(num_instances: int = 1) -> LTDETRKeypointDetectionTransformInput:
    """Returns an image with a red, green, and blue dot at the three keypoints."""
    height, width = 120, 200
    points = np.array([[60, 40], [140, 40], [100, 80]])
    image = np.zeros((height, width, 3), dtype=np.uint8)
    for (x, y), color in zip(points, _COLORS):
        image[y - 6 : y + 7, x - 6 : x + 7] = color
    return {
        "image": image,
        "bboxes": np.array([[0.5, 0.5, 0.6, 0.6]] * num_instances).reshape(-1, 4),
        "class_labels": np.arange(num_instances, dtype=np.int64),
        "keypoints": np.array([points / [width, height]] * num_instances).reshape(
            -1, 3, 2
        ),
        "keypoint_visibility": np.array([[2, 1, 2]] * num_instances).reshape(-1, 3),
        "areas": np.full((num_instances,), 0.18),
    }


def _assert_keypoints_on_dots(
    output: LTDETRKeypointDetectionTransformOutput, colors: list[tuple[int, int, int]]
) -> None:
    image = output["image"]
    height, width = image.shape[:2]
    for keypoints, visibility in zip(
        output["keypoints"], output["keypoint_visibility"]
    ):
        for (x, y), vis, color in zip(keypoints, visibility, colors):
            # Labeled keypoints can be slightly outside of the image.
            if vis > 0 and 0 <= x < 1 and 0 <= y < 1:
                pixel = image[int(y * height), int(x * width)]
                np.testing.assert_allclose(pixel, np.array(color) / 255, atol=0.2)


class TestLTDETRKeypointDetectionTransform:
    @pytest.mark.parametrize(
        "kwargs",
        [
            {},
            {
                "random_zoom_out": LTDETRKeypointDetectionRandomZoomOutArgs(
                    prob=1.0, side_range=(1.5, 2.0), step_start=0, step_stop=None
                )
            },
            {"random_rotate_90": RandomRotate90Args(prob=1.0)},
            {"random_rotate": RandomRotationArgs(prob=1.0, degrees=30)},
            {
                "random_iou_crop": LTDETRKeypointDetectionRandomIoUCropArgs(
                    prob=1.0, min_scale=0.5, step_start=0, step_stop=None
                )
            },
            {
                "mosaic": LTDETRKeypointDetectionMosaicArgs(
                    prob=1.0, step_start=0, step_stop=None
                )
            },
            {
                "mosaic": LTDETRKeypointDetectionMosaicArgs(
                    prob=1.0,
                    rotation_range=10.0,
                    translation_range=(0.1, 0.1),
                    scaling_range=(0.8, 1.2),
                    step_start=0,
                    step_stop=None,
                )
            },
        ],
    )
    def test___call____keypoints_follow_image(self, kwargs: dict[str, Any]) -> None:
        mosaic = kwargs.get("mosaic")
        has_rotation = "random_rotate" in kwargs or (
            mosaic is not None and mosaic.rotation_range > 0
        )
        transform = LTDETRKeypointDetectionTrainTransform(
            _train_args(**kwargs, image_size=(320, 320))
        )
        for _ in range(10):
            output = transform(_input(num_instances=2))
            num_instances = len(output["bboxes"])
            assert output["image"].shape == (320, 320, 3)
            assert output["class_labels"].shape == (num_instances,)
            assert output["keypoints"].shape == (num_instances, 3, 2)
            assert output["keypoint_visibility"].shape == (num_instances, 3)
            bbox_areas = output["bboxes"][:, 2] * output["bboxes"][:, 3]
            if has_rotation:
                assert np.all(output["areas"] < 0.5 * bbox_areas)
            else:
                np.testing.assert_allclose(output["areas"], 0.5 * bbox_areas, rtol=1e-4)
            _assert_keypoints_on_dots(output, colors=_COLORS)

    @pytest.mark.parametrize(
        "horizontal_prob, vertical_prob, expected_order",
        [(1.0, 0.0, [1, 0, 2]), (0.0, 1.0, [1, 0, 2]), (1.0, 1.0, [0, 1, 2])],
    )
    def test___call____flip(
        self, horizontal_prob: float, vertical_prob: float, expected_order: list[int]
    ) -> None:
        transform = LTDETRKeypointDetectionTrainTransform(
            _train_args(
                random_flip=LTDETRKeypointDetectionRandomFlipArgs(
                    horizontal_prob=horizontal_prob, vertical_prob=vertical_prob
                ),
                flip_idx=[1, 0, 2],
            )
        )
        output = transform(_input())
        _assert_keypoints_on_dots(output, colors=[_COLORS[i] for i in expected_order])
        expected_visibility = [[2, 1, 2][i] for i in expected_order]
        assert output["keypoint_visibility"].tolist() == [expected_visibility]

    @pytest.mark.parametrize(
        "kwargs",
        [
            {
                "random_flip": LTDETRKeypointDetectionRandomFlipArgs(
                    horizontal_prob=1.0, vertical_prob=0.0
                )
            },
            {
                "random_flip": LTDETRKeypointDetectionRandomFlipArgs(
                    horizontal_prob=0.0, vertical_prob=1.0
                )
            },
            {"random_rotate_90": RandomRotate90Args(prob=1.0)},
            {"random_rotate": RandomRotationArgs(prob=1.0, degrees=45)},
        ],
    )
    def test___call____keypoints_stay_on_bbox_corners(
        self, kwargs: dict[str, Any]
    ) -> None:
        transform = LTDETRKeypointDetectionTrainTransform(
            _train_args(**kwargs, flip_idx=[0, 1, 2, 3], image_size=(640, 640))
        )
        corners = np.array([[0.4, 0.3], [0.6, 0.3], [0.6, 0.6], [0.4, 0.6]])
        for _ in range(10):
            output = transform(
                {
                    # Small image to make offsets of one pixel visible after the resize.
                    "image": np.zeros((64, 64, 3), dtype=np.uint8),
                    "bboxes": np.array([[0.5, 0.45, 0.2, 0.3]]),
                    "class_labels": np.array([0]),
                    "keypoints": corners[None],
                    "keypoint_visibility": np.full((1, 4), 2),
                    "areas": np.array([0.06]),
                }
            )
            keypoints = output["keypoints"][0]
            center, size = output["bboxes"][0, :2], output["bboxes"][0, 2:]
            np.testing.assert_allclose(
                keypoints.min(axis=0), center - size / 2, atol=1e-4
            )
            np.testing.assert_allclose(
                keypoints.max(axis=0), center + size / 2, atol=1e-4
            )

    def test___call____flip_keeps_keypoints_on_border(self) -> None:
        transform = LTDETRKeypointDetectionTrainTransform(
            _train_args(
                random_flip=LTDETRKeypointDetectionRandomFlipArgs(
                    horizontal_prob=1.0, vertical_prob=1.0
                ),
                flip_idx=[0, 1, 2],
            )
        )
        transform_input = _input()
        transform_input["image"] = np.zeros((64, 64, 3), dtype=np.uint8)
        transform_input["keypoints"] = np.array([[[1.0, 1.0], [0.0, 0.0], [0.5, 0.5]]])
        output = transform(transform_input)
        np.testing.assert_allclose(
            output["keypoints"], [[[0.0, 0.0], [1.0, 1.0], [0.5, 0.5]]], atol=1e-6
        )
        assert output["keypoint_visibility"].tolist() == [[2, 1, 2]]

    def test___call____no_instances(self) -> None:
        transform = LTDETRKeypointDetectionTrainTransform(
            _train_args(
                mosaic=LTDETRKeypointDetectionMosaicArgs(
                    prob=1.0, step_start=0, step_stop=None
                )
            )
        )
        output = transform(_input(num_instances=0))
        assert output["bboxes"].shape == (0, 4)
        assert output["keypoints"].shape == (0, 3, 2)

    def test___call____val(self) -> None:
        transform_args = LTDETRKeypointDetectionValTransformArgs(normalize=None)
        transform_args.resolve_auto(model_init_args={"image_size": (64, 96)})
        transform = LTDETRKeypointDetectionValTransform(transform_args)
        transform_input = _input()
        # Annotated outside of the image.
        transform_input["keypoints"][0, 0] = [1.2, 0.5]
        output = transform(transform_input)
        assert output["image"].shape == (64, 96, 3)
        assert output["keypoint_visibility"].tolist() == [[2, 1, 2]]
        np.testing.assert_allclose(
            output["keypoints"], transform_input["keypoints"], atol=1e-6
        )
        np.testing.assert_allclose(output["areas"], transform_input["areas"])

    @pytest.mark.parametrize(
        "random_iou_crop, expected_visibility",
        [
            (None, 2),
            (
                LTDETRKeypointDetectionRandomIoUCropArgs(
                    prob=1.0,
                    max_scale=0.9,
                    sampler_options=[0.0],
                    step_start=0,
                    step_stop=None,
                ),
                0,
            ),
        ],
    )
    def test___call____keypoint_outside_image(
        self,
        random_iou_crop: LTDETRKeypointDetectionRandomIoUCropArgs | None,
        expected_visibility: int,
    ) -> None:
        transform = LTDETRKeypointDetectionTrainTransform(
            _train_args(random_iou_crop=random_iou_crop)
        )
        transform_input = _input()
        transform_input["bboxes"] = np.array([[0.5, 0.5, 1.0, 1.0]])
        # Annotated outside of the image.
        transform_input["keypoints"][0, 0] = [1.2, 0.5]
        for _ in range(10):
            visibility = transform(transform_input)["keypoint_visibility"]
            assert visibility[:, 0].tolist() == [expected_visibility]

    def test___call____bbox_outside_image(self) -> None:
        transform_args = LTDETRKeypointDetectionValTransformArgs(normalize=None)
        transform_args.resolve_auto(model_init_args={"image_size": (64, 96)})
        transform = LTDETRKeypointDetectionValTransform(transform_args)
        transform_input = _input(num_instances=3)
        # The first box is partially outside of the image, the second completely. The
        # last one only touches the image.
        transform_input["bboxes"] = np.array(
            [[0.9, 0.5, 0.4, 0.4], [1.5, 0.5, 0.2, 0.2], [1.005, 0.5, 0.01, 0.2]]
        )
        output = transform(transform_input)
        np.testing.assert_allclose(output["bboxes"], [[0.85, 0.5, 0.3, 0.4]], atol=1e-6)
        assert output["class_labels"].tolist() == [0]
        assert output["keypoints"].shape == (1, 3, 2)
        # The annotated area does not depend on the clipped part of the box.
        np.testing.assert_allclose(output["areas"], [0.18], rtol=1e-4)

    def test___call____rotation_keeps_area(self) -> None:
        transform = LTDETRKeypointDetectionTrainTransform(
            _train_args(
                random_rotate=RandomRotationArgs(prob=1.0, degrees=45),
                image_size=(320, 320),
            )
        )
        transform_input = _input()
        # Stays inside of the image for all rotations.
        transform_input["bboxes"] = np.array([[0.5, 0.5, 0.05, 0.5]])
        transform_input["areas"] = np.array([0.0125])
        for _ in range(10):
            output = transform(transform_input)
            np.testing.assert_allclose(output["areas"], [0.0125], rtol=1e-3)

    def test___call____mosaic_rotation_keeps_area(self) -> None:
        transform = LTDETRKeypointDetectionTrainTransform(
            _train_args(
                mosaic=LTDETRKeypointDetectionMosaicArgs(
                    prob=1.0, rotation_range=20.0, step_start=0, step_stop=None
                ),
                image_size=(320, 320),
            )
        )
        transform_input = _input()
        # Stays inside of the mosaic for all rotations.
        transform_input["bboxes"] = np.array([[0.5, 0.5, 0.05, 0.2]])
        transform_input["areas"] = np.array([0.005])
        for _ in range(10):
            output = transform(transform_input)
            # Every image covers a quarter of the mosaic.
            np.testing.assert_allclose(output["areas"], 0.005 / 4, rtol=1e-3)

    def test___call____flip_idx_wrong_length(self) -> None:
        transform = LTDETRKeypointDetectionTrainTransform(_train_args(flip_idx=[1, 0]))
        with pytest.raises(ValueError, match="'flip_idx' to have 3 entries"):
            transform(_input())


class TestLTDETRKeypointDetectionTrainTransformArgs:
    @pytest.mark.parametrize(
        "image_size, mosaic, expected",
        [
            ("auto", {}, 320),
            ((320, 320), {}, 160),
            ((1280, 1280), {}, 640),
            ((640, 1280), {}, 640),
            ((1280, 1280), {"output_size": 320}, 320),
        ],
    )
    def test_resolve_auto__mosaic_output_size(
        self, image_size: Any, mosaic: dict[str, Any], expected: int
    ) -> None:
        transform_args = LTDETRKeypointDetectionTrainTransformArgs.model_validate(
            {"image_size": image_size, "mosaic": mosaic, "random_flip": None}
        )
        transform_args.resolve_auto(model_init_args={"patch_size": 16})
        transform = LTDETRKeypointDetectionTrainTransform(transform_args)
        assert transform._transform_compose.mosaic is not None
        assert transform._transform_compose.mosaic.output_size == expected

    def test_resolve_auto__mosaic_max_size_too_small(self) -> None:
        transform_args = LTDETRKeypointDetectionTrainTransformArgs(
            mosaic=LTDETRKeypointDetectionMosaicArgs(max_size=320)
        )
        with pytest.raises(ValueError, match="mosaic max_size"):
            transform_args.resolve_auto(model_init_args={})

    def test_resolve_step_schedule(self) -> None:
        transform_args = LTDETRKeypointDetectionTrainTransformArgs.model_validate(
            {"random_iou_crop": {"prob": 0.5}}
        )
        transform_args.resolve_step_schedule(
            total_steps=920,
            num_batches_per_epoch_per_device=10,
            gradient_accumulation_steps=1,
        )
        assert transform_args.mosaic is not None
        assert transform_args.mixup is not None
        assert transform_args.copyblend is not None
        assert transform_args.random_zoom_out is not None
        assert transform_args.random_iou_crop is not None
        assert transform_args.photometric_distort is not None
        assert (transform_args.mosaic.step_start, transform_args.mosaic.step_stop) == (
            40,
            470,
        )
        for args in (
            transform_args.mixup,
            transform_args.copyblend,
            transform_args.random_zoom_out,
            transform_args.random_iou_crop,
        ):
            assert (args.step_start, args.step_stop) == (40, 900)
        assert transform_args.photometric_distort.step_stop is None

    def test_resolve_step_schedule__late_mixup_start(self) -> None:
        transform_args = LTDETRKeypointDetectionTrainTransformArgs(
            mixup=LTDETRKeypointDetectionMixUpArgs(step_start=1000)
        )
        transform_args.resolve_step_schedule(
            total_steps=920,
            num_batches_per_epoch_per_device=10,
            gradient_accumulation_steps=1,
        )
        assert transform_args.mixup is None

    @pytest.mark.parametrize("flip_idx", [[1, 0, 1], [1, 2, 0]])
    def test_flip_idx__invalid(self, flip_idx: list[int]) -> None:
        with pytest.raises(ValueError, match="flip_idx"):
            LTDETRKeypointDetectionTrainTransformArgs(flip_idx=flip_idx)

    @pytest.mark.parametrize("flip_idx, has_flip", [(None, False), ([1, 0, 2], True)])
    def test_resolve_incompatible__flip_idx(
        self, flip_idx: list[int] | None, has_flip: bool
    ) -> None:
        transform_args = LTDETRKeypointDetectionTrainTransformArgs(flip_idx=flip_idx)
        transform_args.resolve_incompatible()
        assert (transform_args.random_flip is not None) == has_flip


def _item(num_instances: int = 1) -> KeypointDetectionDatasetItem:
    transform_input = _input(num_instances=num_instances)
    return {
        "image_path": "image.png",
        "image": (transform_input["image"] / 255).astype(np.float32),
        "bboxes": transform_input["bboxes"],
        "classes": transform_input["class_labels"],
        "keypoints": transform_input["keypoints"],
        "keypoint_visibility": transform_input["keypoint_visibility"],
        "areas": transform_input["areas"],
        "original_size": (200, 120),
    }


class TestLTDETRKeypointDetectionCollateFunction:
    def test___call__(self) -> None:
        collate = LTDETRKeypointDetectionCollateFunction(
            split="train", transform_args=_train_args()
        )
        batch = collate([_item(num_instances=2), _item(num_instances=0)])
        assert batch["image"].shape == (2, 3, 120, 200)
        assert [bboxes.shape for bboxes in batch["bboxes"]] == [(2, 4), (0, 4)]
        assert [kpts.shape for kpts in batch["keypoints"]] == [(2, 3, 2), (0, 3, 2)]
        assert batch["keypoints"][0].dtype == torch.float32
        assert batch["classes"][0].tolist() == [0, 1]
        torch.testing.assert_close(batch["areas"][0], torch.tensor([0.18, 0.18]))

    @pytest.mark.parametrize("split, expected", [("train", 1), ("val", 2)])
    def test___call____instances_without_labeled_keypoints(
        self, split: Any, expected: int
    ) -> None:
        collate = LTDETRKeypointDetectionCollateFunction(
            split=split, transform_args=_train_args()
        )
        item = _item(num_instances=2)
        item["keypoint_visibility"][0] = 0
        batch = collate([item])
        assert len(batch["bboxes"][0]) == expected
        assert batch["classes"][0][-1] == 1

    def test___call____mixup(self) -> None:
        collate = LTDETRKeypointDetectionCollateFunction(
            split="train",
            transform_args=_train_args(
                mixup=LTDETRKeypointDetectionMixUpArgs(
                    prob=1.0, step_start=0, step_stop=None
                )
            ),
        )
        batch = collate([_item(num_instances=1), _item(num_instances=2)])
        assert [len(kpts) for kpts in batch["keypoints"]] == [3, 3]
        assert [len(areas) for areas in batch["areas"]] == [3, 3]

    def test___call____copyblend(self) -> None:
        collate = LTDETRKeypointDetectionCollateFunction(
            split="train",
            transform_args=_train_args(
                copyblend=LTDETRKeypointDetectionCopyBlendArgs(
                    prob=1.0, step_start=0, step_stop=None
                )
            ),
        )
        item = _item()
        # The blue keypoint is outside of the box.
        item["bboxes"] = np.array([[0.5, 0.35, 0.6, 0.4]])
        empty_item = _item(num_instances=0)
        empty_item["image"] = np.zeros_like(empty_item["image"])
        batch = collate([item, empty_item])
        assert [len(kpts) for kpts in batch["keypoints"]] == [2, 1]
        # The second image only contains the copied object.
        assert batch["keypoint_visibility"][1].tolist() == [[2, 1, 0]]
        image = batch["image"][1]
        for (x, y), channel in zip(batch["keypoints"][1][0][:2], (0, 1)):
            pixel = image[:, int(y * 120), int(x * 200)]
            assert pixel.argmax() == channel
            assert pixel[channel] > 0.4

    def test___call____copyblend_keypoints_on_bbox_edge(self) -> None:
        collate = LTDETRKeypointDetectionCollateFunction(
            split="train",
            transform_args=_train_args(
                copyblend=LTDETRKeypointDetectionCopyBlendArgs(
                    prob=1.0, step_start=0, step_stop=None
                )
            ),
        )
        item = _item()
        # Tight box around the keypoints, shifted by one pixel.
        item["bboxes"] = np.array([[101 / 200, 60 / 120, 80 / 200, 40 / 120]])
        batch = collate([item, _item(num_instances=0)])
        assert batch["keypoint_visibility"][1].tolist() == [[2, 1, 2]]

    @pytest.mark.parametrize(
        "split, expected_classes", [("train", [0]), ("val", [0, 1, 2])]
    )
    def test___call____small_bboxes(
        self, split: Literal["train", "val"], expected_classes: list[int]
    ) -> None:
        transform_args = (
            _train_args()
            if split == "train"
            else LTDETRKeypointDetectionValTransformArgs()
        )
        collate = LTDETRKeypointDetectionCollateFunction(
            split=split, transform_args=transform_args
        )
        item = _item(num_instances=3)
        # The image has a size of 200x120 pixels.
        item["bboxes"] = np.array(
            [
                [0.5, 0.5, 4.5 / 200, 4.5 / 120],
                [0.5, 0.5, 3.5 / 200, 30 / 120],
                [0.5, 0.5, 30 / 200, 3.5 / 120],
            ]
        )
        batch = collate([item])
        assert batch["classes"][0].tolist() == expected_classes
        for key in ("bboxes", "keypoints", "keypoint_visibility", "areas"):
            assert len(batch[key][0]) == len(expected_classes)  # type: ignore[literal-required]

    def test___call____default_probabilities(self) -> None:
        collate = LTDETRKeypointDetectionCollateFunction(
            split="train",
            transform_args=_train_args(
                mixup=LTDETRKeypointDetectionMixUpArgs(step_start=0, step_stop=None),
                copyblend=LTDETRKeypointDetectionCopyBlendArgs(
                    step_start=0, step_stop=None
                ),
            ),
        )
        np.random.seed(0)
        # Every image has 1 instance if unchanged, 2 after mixup, and 3 after copyblend.
        num_instances = [
            len(collate([_item(), _item()])["bboxes"][0]) for _ in range(2000)
        ]
        fractions = np.bincount(num_instances, minlength=4) / len(num_instances)
        np.testing.assert_allclose(fractions, [0.0, 0.25, 0.25, 0.5], atol=0.04)
