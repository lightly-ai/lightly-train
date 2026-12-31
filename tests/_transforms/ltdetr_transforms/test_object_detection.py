#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

from __future__ import annotations

import itertools
import multiprocessing
from typing import Any, Literal

import cv2
import numpy as np
import pytest
from albumentations import BboxParams
from numpy.typing import NDArray
from torch import Tensor
from torch.utils.data import DataLoader

from lightly_train._data.infinite_cycle_iterator import InfiniteCycleIterator
from lightly_train._task_models.ltdetr_object_detection.transforms import (
    DINOv2LTDETRObjectDetectionTrainTransformArgsV2,
    LTDETRObjectDetectionCopyBlendArgs,
    LTDETRObjectDetectionMixUpArgs,
    LTDETRObjectDetectionScaleJitterArgs,
    LTDETRObjectDetectionTrainTransformArgs,
    LTDETRObjectDetectionValTransformArgs,
    LTDETRv2ObjectDetectionTrainTransformArgs,
)
from lightly_train._task_models.picodet_object_detection.transforms import (
    PicoDetObjectDetectionTrainTransformArgs,
)
from lightly_train._transforms.ltdetr_transforms.object_detection import (
    LTDETRObjectDetectionCollateFunction,
    LTDETRObjectDetectionTransform,
    LTDETRObjectDetectionTransformArgs,
    LTDETRObjectDetectionTransformInput,
)
from lightly_train._transforms.transform import (
    ChannelDropArgs,
    MosaicArgs,
    NormalizeArgs,
    RandomFlipArgs,
    RandomIoUCropArgs,
    RandomPhotometricDistortArgs,
    RandomRotate90Args,
    RandomRotationArgs,
    RandomZoomOutArgs,
    ResizeArgs,
    ScaleJitterArgs,
)
from lightly_train.types import ObjectDetectionBatch, ObjectDetectionDatasetItem

from ... import helpers


def _get_channel_drop_args() -> ChannelDropArgs:
    return ChannelDropArgs(
        num_channels_keep=3,
        weight_drop=(1.0, 1.0, 0.0, 0.0),
    )


def _get_random_flip_args() -> RandomFlipArgs:
    return RandomFlipArgs(horizontal_prob=0.5, vertical_prob=0.5)


def _get_random_rotate_90_args() -> RandomRotate90Args:
    return RandomRotate90Args(prob=0.3)


def _get_random_rotate_args() -> RandomRotationArgs:
    return RandomRotationArgs(prob=0.4, degrees=30.0)


def _get_photometric_distort_args(
    *,
    step_start: int = 0,
    step_stop: int | None = None,
) -> RandomPhotometricDistortArgs:
    return RandomPhotometricDistortArgs(
        brightness=(0.8, 1.2),
        contrast=(0.8, 1.2),
        saturation=(0.8, 1.2),
        hue=(-0.1, 0.1),
        prob=0.5,
        step_start=step_start,
        step_stop=step_stop,
    )


def _get_random_zoom_out_args(
    *,
    step_start: int = 0,
    step_stop: int | None = None,
) -> RandomZoomOutArgs:
    return RandomZoomOutArgs(
        prob=0.5,
        fill=0.0,
        side_range=(1.0, 1.5),
        step_start=step_start,
        step_stop=step_stop,
    )


def _get_random_iou_crop_args(
    *,
    step_start: int = 0,
    step_stop: int | None = None,
) -> RandomIoUCropArgs:
    return RandomIoUCropArgs(
        min_scale=0.3,
        max_scale=1.0,
        min_aspect_ratio=0.5,
        max_aspect_ratio=2.0,
        sampler_options=None,
        crop_trials=40,
        iou_trials=1000,
        prob=1.0,
        step_start=step_start,
        step_stop=step_stop,
    )


def _get_resize_args() -> ResizeArgs:
    return ResizeArgs(
        height=64,
        width=64,
    )


def _get_scale_jitter_args(
    *,
    step_stop: int | None = None,
) -> LTDETRObjectDetectionScaleJitterArgs:
    return LTDETRObjectDetectionScaleJitterArgs(
        sizes=None,
        min_scale=0.76,
        max_scale=1.27,
        num_scales=13,
        prob=1.0,
        divisible_by=14,
        step_stop=step_stop,
    )


def _get_mosaic_args(
    *,
    step_start: int = 0,
    step_stop: int | None = 100,
) -> MosaicArgs:
    return MosaicArgs(
        prob=1.0,
        step_start=step_start,
        step_stop=step_stop,
        output_size=32,
        max_size=None,
        rotation_range=10.0,
        translation_range=(0.1, 0.1),
        scaling_range=(0.5, 1.5),
        fill_value=0,
        max_cached_images=50,
        random_pop=True,
    )


def _get_normalize_args() -> NormalizeArgs:
    return NormalizeArgs()


def _get_mixup_args(
    *,
    step_start: int,
    step_stop: int,
) -> LTDETRObjectDetectionMixUpArgs:
    return LTDETRObjectDetectionMixUpArgs(
        prob=1.0,
        step_start=step_start,
        step_stop=step_stop,
    )


def _get_copyblend_args(
    *,
    step_start: int,
    step_stop: int,
) -> LTDETRObjectDetectionCopyBlendArgs:
    return LTDETRObjectDetectionCopyBlendArgs(
        prob=1.0,
        step_start=step_start,
        step_stop=step_stop,
        area_threshold=1,
        num_objects=1,
        expand_ratios=(0.1, 0.25),
    )


def _get_image_size() -> tuple[int, int]:
    return (64, 64)


def _get_bbox_params() -> BboxParams:
    return BboxParams(
        format="yolo",
        label_fields=["class_labels"],
        min_area=0,
        min_visibility=0.0,
    )


def _get_item() -> ObjectDetectionDatasetItem:
    return {
        "image_path": "img.png",
        "image": np.zeros((64, 64, 3), dtype=np.uint8),
        "bboxes": np.array([[0.5, 0.5, 0.4, 0.4]]),
        "classes": np.array([1], dtype=np.int64),
        "original_size": (64, 64),
    }


def _get_scale_jitter_collate_fn(
    *,
    scale_jitter: dict[str, Any] | None,
    transform_args_cls: type[
        LTDETRObjectDetectionTransformArgs
    ] = LTDETRObjectDetectionTrainTransformArgs,
    split: Literal["train", "val"] = "train",
) -> LTDETRObjectDetectionCollateFunction:
    if scale_jitter is not None:
        scale_jitter = {"step_stop": None, **scale_jitter}
    transform_args = transform_args_cls.model_validate(
        {
            "image_size": _get_image_size(),
            "scale_jitter": scale_jitter,
            "mixup": None,
            "copyblend": None,
        }
    )
    transform_args.resolve_auto(model_init_args={})
    return LTDETRObjectDetectionCollateFunction(
        split=split, transform_args=transform_args
    )


_SCALE_JITTER_SIZES = [(32, 64), (96, 64), (64, 128)]
_NO_SAMPLE_AUGMENTATIONS: dict[str, Any] = {
    "photometric_distort": None,
    "random_zoom_out": None,
    "random_iou_crop": None,
    "random_flip": None,
    "normalize": None,
}
_ALWAYS_ACTIVE = {"step_start": 0, "step_stop": None}
_MIXUP = {"prob": 0.5, **_ALWAYS_ACTIVE}
_COPYBLEND = {
    "prob": 0.5,
    "area_threshold": 100,
    "num_objects": 3,
    "expand_ratios": (0.1, 0.25),
    **_ALWAYS_ACTIVE,
}
_MOSAIC = {
    "prob": 0.5,
    "output_size": "auto",
    "max_size": None,
    "rotation_range": 10.0,
    "translation_range": (0.1, 0.1),
    "scaling_range": (0.5, 1.5),
    "fill_value": 0,
    "max_cached_images": 5,
    "random_pop": True,
    **_ALWAYS_ACTIVE,
}


class _Pipeline:
    """Applies the sample transform and the collate function like a dataloader."""

    def __init__(
        self,
        transform_args: dict[str, Any],
        transform_args_cls: type[
            LTDETRObjectDetectionTransformArgs
        ] = LTDETRObjectDetectionTrainTransformArgs,
    ) -> None:
        args = transform_args_cls.model_validate(transform_args)
        args.resolve_auto(model_init_args={})
        self.transform = LTDETRObjectDetectionTransform(args)
        self.collate_fn = LTDETRObjectDetectionCollateFunction(
            split="train", transform_args=args
        )
        self.sample_sizes: set[tuple[int, int]] = set()

    def set_step(self, step: int) -> None:
        self.transform.set_step(step)
        self.collate_fn.set_step(step)
        self.sample_sizes = set()

    def __call__(self, items: list[ObjectDetectionDatasetItem]) -> ObjectDetectionBatch:
        batch: list[ObjectDetectionDatasetItem] = []
        for item in items:
            out = self.transform(
                {
                    "image": item["image"],  # type: ignore[typeddict-item]
                    "bboxes": item["bboxes"],  # type: ignore[typeddict-item]
                    "class_labels": item["classes"],  # type: ignore[typeddict-item]
                }
            )
            self.sample_sizes.add(out["image"].shape[:2])
            batch.append(
                {
                    **item,  # type: ignore[typeddict-item]
                    "image": out["image"],
                    "bboxes": out["bboxes"],
                    "classes": out["class_labels"],
                }
            )
        return self.collate_fn(batch)


def _get_items(
    image_sizes: tuple[tuple[int, int], ...] = ((48, 64), (105, 140)),
) -> list[ObjectDetectionDatasetItem]:
    return [
        {
            "image_path": "img.png",
            "image": np.random.randint(0, 256, (*size, 3), dtype=np.uint8),
            "bboxes": np.array([[0.4, 0.6, 0.4, 0.5]]),
            "classes": np.array([1], dtype=np.int64),
            "original_size": size,
        }
        for size in image_sizes
    ]


PossibleArgsTuple = (
    [None, _get_channel_drop_args()],
    [None, _get_photometric_distort_args()],
    [None, _get_random_zoom_out_args()],
    [None, _get_random_iou_crop_args()],
    [None, _get_random_flip_args()],
    [None, _get_random_rotate_90_args()],
    [None, _get_random_rotate_args()],
    [None, _get_resize_args()],
    [None, _get_normalize_args()],
    [None, _get_scale_jitter_args()],
    [None, _get_mosaic_args()],
)

possible_tuples = list(itertools.product(*PossibleArgsTuple))


class TestObjectDetectionTransform:
    @pytest.mark.parametrize(
        "channel_drop, photometric_distort, random_zoom_out, random_iou_crop, random_flip, random_rotate_90, random_rotate, resize, normalize, scale_jitter, mosaic",
        possible_tuples,
    )
    def test___all_args_combinations(
        self,
        channel_drop: ChannelDropArgs | None,
        photometric_distort: RandomPhotometricDistortArgs | None,
        random_zoom_out: RandomZoomOutArgs | None,
        random_flip: RandomFlipArgs | None,
        random_rotate_90: RandomRotate90Args | None,
        random_rotate: RandomRotationArgs | None,
        scale_jitter: ScaleJitterArgs | None,
        resize: ResizeArgs | None,
        random_iou_crop: RandomIoUCropArgs | None,
        normalize: NormalizeArgs | None,
        mosaic: MosaicArgs | None,
    ) -> None:
        image_size = _get_image_size()
        bbox_params = _get_bbox_params()

        transform_args = LTDETRObjectDetectionTransformArgs(
            channel_drop=channel_drop,
            num_channels=3,
            photometric_distort=photometric_distort,
            random_zoom_out=random_zoom_out,
            random_iou_crop=random_iou_crop,
            random_flip=random_flip,
            random_rotate_90=random_rotate_90,
            random_rotate=random_rotate,
            image_size=image_size,
            bbox_params=bbox_params,
            resize=resize,
            scale_jitter=scale_jitter,
            normalize=normalize,
            mosaic=mosaic,
        )
        transform_args.resolve_auto(model_init_args={})
        transform = LTDETRObjectDetectionTransform(transform_args)

        # Create a synthetic image and bounding boxes.
        num_channels = transform_args.num_channels
        assert num_channels != "auto"
        img: NDArray[np.uint8] = np.random.randint(
            0, 256, (128, 128, num_channels), dtype=np.uint8
        )
        # YOLO normalized format: (cx, cy, w, h) in [0, 1].
        bboxes = np.array([[0.234375, 0.234375, 0.3125, 0.3125]], dtype=np.float64)
        class_labels = np.array([1], dtype=np.int64)

        tr_input: LTDETRObjectDetectionTransformInput = {
            "image": img,
            "bboxes": bboxes,
            "class_labels": class_labels,
        }
        tr_output = transform(tr_input)
        assert tr_output["image"].dtype == np.float32
        assert "bboxes" in tr_output
        assert tr_output["bboxes"].dtype == np.float64
        assert "class_labels" in tr_output
        assert tr_output["class_labels"].dtype == np.int64

    def test__call__workers(self) -> None:
        # Photometric distort is the only random transform. It has nested transforms
        # that albumentations doesn't seed.
        photometric_distort = _get_photometric_distort_args()
        photometric_distort.prob = 1.0
        transform_args = LTDETRObjectDetectionTransformArgs(
            channel_drop=None,
            num_channels=3,
            photometric_distort=photometric_distort,
            random_zoom_out=None,
            random_iou_crop=None,
            random_flip=None,
            random_rotate_90=None,
            random_rotate=None,
            image_size=(32, 32),
            bbox_params=_get_bbox_params(),
            resize=None,
            normalize=None,
        )
        transform_args.resolve_auto(model_init_args={})
        outputs = helpers.transform_in_workers(
            LTDETRObjectDetectionTransform(transform_args),
            input={
                "image": np.random.randint(0, 255, size=(32, 32, 3), dtype=np.uint8),
                "bboxes": np.array([[0.5, 0.5, 0.4, 0.4]]),
                "class_labels": np.array([1]),
            },
        )
        helpers.assert_all_different(
            [[out["image"].sum().item() for out in worker] for worker in outputs]
        )


class TestObjectDetectionCollateFunction:
    def test__call__(self) -> None:
        transform_args = LTDETRObjectDetectionTransformArgs(
            channel_drop=_get_channel_drop_args(),
            num_channels=3,
            photometric_distort=_get_photometric_distort_args(),
            random_zoom_out=_get_random_zoom_out_args(),
            random_iou_crop=_get_random_iou_crop_args(),
            random_flip=_get_random_flip_args(),
            random_rotate_90=_get_random_rotate_90_args(),
            random_rotate=_get_random_rotate_args(),
            image_size=_get_image_size(),
            bbox_params=_get_bbox_params(),
            scale_jitter=_get_scale_jitter_args(),
            resize=_get_resize_args(),
            normalize=_get_normalize_args(),
        )
        transform_args.resolve_auto(model_init_args={})
        collate_fn = LTDETRObjectDetectionCollateFunction(
            split="train", transform_args=transform_args
        )

        sample1: ObjectDetectionDatasetItem = {
            "image_path": "img1.png",
            "image": np.random.randint(0, 256, (128, 128, 3), dtype=np.uint8),
            "bboxes": np.array([[0.234375, 0.234375, 0.3125, 0.3125]]),
            "classes": np.array([1], dtype=np.int64),
            "original_size": (128, 128),
        }
        sample2: ObjectDetectionDatasetItem = {
            "image_path": "img2.png",
            "image": np.random.randint(0, 256, (64, 64, 3), dtype=np.uint8),
            "bboxes": np.array([[0.46875, 0.46875, 0.3125, 0.3125]]),
            "classes": np.array([2], dtype=np.int64),
            "original_size": (64, 64),
        }
        batch = [sample1, sample2]

        out = collate_fn(batch)
        assert isinstance(out["image"], Tensor)
        assert isinstance(out["bboxes"], list)
        assert isinstance(out["classes"], list)
        assert isinstance(out["original_size"], list)
        assert all(isinstance(bbox, Tensor) for bbox in out["bboxes"])
        assert all(isinstance(classes, Tensor) for classes in out["classes"])
        assert out["original_size"] == [(128, 128), (64, 64)]

    def test__call____empty_bboxes_list(self) -> None:
        transform_args = LTDETRObjectDetectionValTransformArgs(
            image_size=_get_image_size(),
            bbox_params=_get_bbox_params(),
        )
        transform_args.resolve_auto(model_init_args={})
        collate_fn = LTDETRObjectDetectionCollateFunction(
            split="val", transform_args=transform_args
        )

        # Albumentations <1.4 returns boxes as lists.
        empty_sample: ObjectDetectionDatasetItem = {
            "image_path": "img1.png",
            "image": np.zeros((64, 64, 3), dtype=np.uint8),
            "bboxes": [],  # type: ignore[typeddict-item]
            "classes": np.array([], dtype=np.int64),
            "original_size": (64, 64),
        }
        sample: ObjectDetectionDatasetItem = {
            "image_path": "img2.png",
            "image": np.zeros((64, 64, 3), dtype=np.uint8),
            "bboxes": np.array([[0.5, 0.5, 0.25, 0.25]]),
            "classes": np.array([1], dtype=np.int64),
            "original_size": (64, 64),
        }

        out = collate_fn([empty_sample, sample])

        assert [tuple(bboxes.shape) for bboxes in out["bboxes"]] == [(0, 4), (1, 4)]
        assert [tuple(classes.shape) for classes in out["classes"]] == [(0,), (1,)]

    def test_requires_dataloader_reinitialization(self) -> None:
        transform_args = LTDETRObjectDetectionTrainTransformArgs(
            image_size=_get_image_size(),
            bbox_params=_get_bbox_params(),
            mixup=_get_mixup_args(
                step_start=1,
                step_stop=2,
            ),
            copyblend=_get_copyblend_args(
                step_start=2,
                step_stop=4,
            ),
            scale_jitter=_get_scale_jitter_args(
                step_stop=3,
            ),
        )
        transform_args.resolve_auto(model_init_args={})

        collate_fn = LTDETRObjectDetectionCollateFunction(
            split="train",
            transform_args=transform_args,
        )

        assert collate_fn.requires_dataloader_reinitialization() is False

        collate_fn.set_step(1)
        assert collate_fn.requires_dataloader_reinitialization() is True
        assert collate_fn.requires_dataloader_reinitialization() is True
        collate_fn.mark_dataloader_as_reinitialized()
        assert collate_fn.requires_dataloader_reinitialization() is False

        collate_fn.set_step(2)
        assert collate_fn.requires_dataloader_reinitialization() is True
        collate_fn.mark_dataloader_as_reinitialized()
        assert collate_fn.requires_dataloader_reinitialization() is False

        collate_fn.set_step(3)
        assert collate_fn.requires_dataloader_reinitialization() is True
        collate_fn.mark_dataloader_as_reinitialized()
        assert collate_fn.requires_dataloader_reinitialization() is False

        collate_fn.set_step(4)
        assert collate_fn.requires_dataloader_reinitialization() is True
        collate_fn.mark_dataloader_as_reinitialized()
        assert collate_fn.requires_dataloader_reinitialization() is False

    @pytest.mark.parametrize(
        "transform_args_cls, scale_jitter, expected",
        [
            (
                LTDETRObjectDetectionTrainTransformArgs,
                # The largest area is neither the largest height nor the last size.
                {"sizes": [(32, 160), (96, 128), (128, 64)], "divisible_by": None},
                (96, 128),
            ),
            (
                LTDETRObjectDetectionTrainTransformArgs,
                {"sizes": [(32, 32), (90, 90)], "divisible_by": 32, "prob": 0.5},
                (96, 96),
            ),
            (
                LTDETRObjectDetectionTrainTransformArgs,
                {
                    "sizes": None,
                    "min_scale": 0.5,
                    "max_scale": 2.0,
                    "num_scales": 4,
                    "divisible_by": 32,
                },
                (128, 128),
            ),
            # Batches without scale jitter use the image size.
            (
                LTDETRObjectDetectionTrainTransformArgs,
                {"sizes": [(32, 32)], "divisible_by": None, "prob": 0.5},
                (64, 64),
            ),
            (
                LTDETRObjectDetectionTrainTransformArgs,
                {"sizes": [(32, 32)], "divisible_by": None, "step_stop": 5},
                (64, 64),
            ),
            # The image size is never used without scale jitter.
            (
                LTDETRObjectDetectionTrainTransformArgs,
                {"sizes": [(32, 32), (48, 48)], "divisible_by": None},
                (48, 48),
            ),
            (PicoDetObjectDetectionTrainTransformArgs, {}, (128, 128)),
        ],
    )
    def test__call____largest_scale_jitter_size(
        self,
        transform_args_cls: type[LTDETRObjectDetectionTransformArgs],
        scale_jitter: dict[str, Any],
        expected: tuple[int, int],
    ) -> None:
        collate_fn = _get_scale_jitter_collate_fn(
            scale_jitter=scale_jitter, transform_args_cls=transform_args_cls
        )
        assert collate_fn.uses_step_dependent_worker_state() is True
        batch = [_get_item(), _get_item()]

        for step in range(2):
            collate_fn.set_step(step)
            for _ in range(5):
                out = collate_fn(batch)
                assert out["image"].shape == (2, 3, *expected)
                for bboxes in out["bboxes"]:
                    np.testing.assert_allclose(
                        bboxes, [[0.5, 0.5, 0.4, 0.4]], rtol=1e-5
                    )

        # Sizes are random again from the third step on.
        collate_fn.set_step(2)
        sizes = {tuple(collate_fn(batch)["image"].shape[-2:]) for _ in range(30)}
        assert sizes != {expected}

    @pytest.mark.parametrize(
        "split, scale_jitter",
        [
            ("val", {"sizes": [(32, 32), (64, 64)], "step_stop": None}),
            ("train", {"sizes": [(32, 32), (128, 128)], "prob": 0.0}),
            ("train", None),
        ],
    )
    def test__call____largest_scale_jitter_size_inactive(
        self, split: Literal["train", "val"], scale_jitter: dict[str, Any] | None
    ) -> None:
        collate_fn = _get_scale_jitter_collate_fn(
            scale_jitter=scale_jitter, split=split
        )
        assert collate_fn.uses_step_dependent_worker_state() is False
        sizes = {
            tuple(collate_fn([_get_item()])["image"].shape[-2:]) for _ in range(30)
        }
        assert sizes == ({(32, 32), (64, 64)} if split == "val" else {(64, 64)})

    @pytest.mark.parametrize("start_step, num_workers", [(0, 2), (2, 0)])
    def test_set_step__largest_scale_jitter_size_dataloader(
        self, start_step: int, num_workers: int
    ) -> None:
        # The largest size is rare to make random draws distinguishable.
        collate_fn = _get_scale_jitter_collate_fn(
            scale_jitter={"sizes": [(32, 32)] * 99 + [(128, 128)], "divisible_by": None}
        )
        # Fork is much faster than spawn but not available on Windows.
        use_fork = num_workers > 0 and "fork" in multiprocessing.get_all_start_methods()
        dataloader: DataLoader[Any] = DataLoader(
            [_get_item() for _ in range(12)],  # type: ignore[arg-type]
            batch_size=1,
            num_workers=num_workers,
            collate_fn=collate_fn,
            multiprocessing_context="fork" if use_fork else None,
        )
        iterator = InfiniteCycleIterator(dataloader)
        gradient_accumulation_steps = 2

        # Same sequence as in the training loop.
        reinit_steps = []
        sizes = []
        for step in range(start_step, start_step + 5):
            collate_fn.set_step(step)
            if collate_fn.requires_dataloader_reinitialization():
                iterator.reset()
                collate_fn.mark_dataloader_as_reinitialized()
                reinit_steps.append(step)
            for _ in range(gradient_accumulation_steps):
                sizes.append(tuple(next(iterator)["image"].shape[-2:]))

        assert reinit_steps == [2]
        num_largest = (2 - start_step) * gradient_accumulation_steps
        assert sizes[:num_largest] == [(128, 128)] * num_largest
        assert (32, 32) in sizes[num_largest:]

    @pytest.mark.parametrize(
        "transform_args_cls",
        [
            LTDETRObjectDetectionTrainTransformArgs,
            DINOv2LTDETRObjectDetectionTrainTransformArgsV2,
            PicoDetObjectDetectionTrainTransformArgs,
        ],
    )
    @pytest.mark.parametrize(
        "augmentations",
        [
            {},
            {"mixup": _MIXUP, "mosaic": _MOSAIC},
            {"copyblend": _COPYBLEND, "mosaic": _MOSAIC},
        ],
        ids=["default", "mixup_mosaic", "copyblend_mosaic"],
    )
    @pytest.mark.parametrize(
        "scale_jitter, step, resized_in_collate, expected_sizes",
        [
            # The first two steps use the largest area.
            ({"step_stop": 10}, 1, True, {(64, 128)}),
            ({"step_stop": 10}, 9, True, set(_SCALE_JITTER_SIZES)),
            ({"step_stop": 10}, 10, True, {(64, 64)}),
            ({"prob": 0.75}, 9, True, {*_SCALE_JITTER_SIZES, (64, 64)}),
            ({"prob": 0.0}, 9, False, {(64, 64)}),
            (None, 9, False, {(64, 64)}),
        ],
    )
    def test__call____scale_jitter_sizes(
        self,
        transform_args_cls: type[LTDETRObjectDetectionTransformArgs],
        augmentations: dict[str, Any],
        scale_jitter: dict[str, Any] | None,
        step: int,
        resized_in_collate: bool,
        expected_sizes: set[tuple[int, int]],
    ) -> None:
        if scale_jitter is not None:
            scale_jitter = {
                "sizes": _SCALE_JITTER_SIZES,
                "divisible_by": None,
                "step_stop": None,
                **scale_jitter,
            }
        pipeline = _Pipeline(
            {"image_size": (64, 64), "scale_jitter": scale_jitter, **augmentations},
            transform_args_cls=transform_args_cls,
        )
        pipeline.set_step(step)
        items = _get_items()
        sizes = {tuple(pipeline(items)["image"].shape[-2:]) for _ in range(100)}
        assert sizes == expected_sizes
        if resized_in_collate:
            # Twice the pixels of the largest size.
            assert max(h * w for h, w in pipeline.sample_sizes) <= 2 * 96 * 128
        else:
            assert pipeline.sample_sizes == {(64, 64)}

    def test__call____scale_jitter_explicit_resize(self) -> None:
        pipeline = _Pipeline(
            {
                "image_size": (64, 64),
                "resize": {"height": 80, "width": 80},
                "scale_jitter": {
                    "sizes": [(96, 96)],
                    "divisible_by": None,
                    "prob": 0.5,
                },
            }
        )
        pipeline.set_step(2)
        items = _get_items()
        sizes = {tuple(pipeline(items)["image"].shape[-2:]) for _ in range(40)}
        assert sizes == {(96, 96), (80, 80)}
        assert pipeline.sample_sizes == {(80, 80)}

    def test__call____scale_jitter_prob(self) -> None:
        collate_fn = _get_scale_jitter_collate_fn(
            scale_jitter={"sizes": [(32, 32)], "divisible_by": None, "prob": 0.8}
        )
        collate_fn.set_step(2)
        sizes = [collate_fn([_get_item()])["image"].shape[-1] for _ in range(400)]
        assert 0.7 < np.mean(np.array(sizes) == 32) < 0.9

    @pytest.mark.parametrize(
        "transform_args_cls",
        [
            LTDETRObjectDetectionTrainTransformArgs,
            PicoDetObjectDetectionTrainTransformArgs,
        ],
    )
    def test__call____scale_jitter_single_resize(
        self, transform_args_cls: type[LTDETRObjectDetectionTransformArgs]
    ) -> None:
        pipeline = _Pipeline(
            {
                **_NO_SAMPLE_AUGMENTATIONS,
                "image_size": (64, 64),
                "scale_jitter": {
                    "sizes": _SCALE_JITTER_SIZES,
                    "divisible_by": None,
                    "step_stop": 10,
                },
                "mixup": None,
                "copyblend": None,
                "mosaic": None,
            },
            transform_args_cls=transform_args_cls,
        )
        items = _get_items(image_sizes=((48, 64), (90, 50), (100, 200)))
        for step in (0, *range(2, 11)):
            pipeline.set_step(step)
            images = pipeline(items)["image"]
            height, width = images.shape[-2:]
            for item, image in zip(items, images):
                expected = cv2.resize(np.asarray(item["image"]), (width, height))
                np.testing.assert_allclose(
                    image.permute(1, 2, 0).numpy(), expected / 255.0, atol=1e-5
                )

    @pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32])
    @pytest.mark.parametrize("num_channels", [1, 3, 5])
    def test__call____scale_jitter_normalize(
        self, dtype: type[Any], num_channels: int
    ) -> None:
        mean = tuple(0.4 + 0.01 * i for i in range(num_channels))
        std = tuple(0.2 + 0.01 * i for i in range(num_channels))
        pipelines = [
            _Pipeline(
                {
                    **_NO_SAMPLE_AUGMENTATIONS,
                    "normalize": {"mean": mean, "std": std},
                    "image_size": (64, 64),
                    "scale_jitter": scale_jitter,
                    "mixup": None,
                    "copyblend": None,
                    "mosaic": None,
                }
            )
            for scale_jitter in ({"sizes": [(64, 64)], "divisible_by": None}, None)
        ]
        item = _get_items()[0]
        image = np.random.randint(0, 256, (48, 80, num_channels)).astype(dtype)
        item["image"] = image / 255 if dtype == np.float32 else image  # type: ignore
        item["image"] = item["image"].astype(dtype)  # type: ignore
        out, expected = [pipeline([item])["image"] for pipeline in pipelines]
        assert out.dtype == expected.dtype
        np.testing.assert_allclose(out.numpy(), expected.numpy(), atol=1e-5)

    @pytest.mark.parametrize("mosaic", [None, _MOSAIC])
    def test__call____scale_jitter_bboxes_at_border(
        self, mosaic: dict[str, Any] | None
    ) -> None:
        # Crops at box borders result in almost degenerate boxes.
        pipeline = _Pipeline(
            {
                "image_size": (64, 64),
                "photometric_distort": None,
                "random_zoom_out": None,
                "random_iou_crop": {"prob": 1.0, **_ALWAYS_ACTIVE},
                "mixup": _MIXUP,
                "copyblend": None,
                "mosaic": mosaic,
            }
        )
        pipeline.set_step(2)
        rng = np.random.default_rng(0)
        for _ in range(150):
            items = _get_items(image_sizes=((120, 210), (90, 330)))
            for item in items:
                height, width = item["original_size"]
                x1, x2 = np.sort(rng.integers(0, width + 1, (2, 100)), axis=0)
                y1, y2 = np.sort(rng.integers(0, height + 1, (2, 100)), axis=0)
                valid = (x1 < x2) & (y1 < y2)
                bboxes = np.stack([x1 + x2, y1 + y2, 2 * (x2 - x1), 2 * (y2 - y1)], 1)
                bboxes = bboxes / (2 * np.array([width, height, width, height]))
                item["bboxes"] = bboxes[valid]
                item["classes"] = np.zeros(valid.sum(), dtype=np.int64)
            out = pipeline(items)
            for out_bboxes in out["bboxes"]:
                assert (out_bboxes[:, 2:] > 0).all()

    def test__call____scale_jitter_bboxes(self) -> None:
        pipeline = _Pipeline(
            {
                **_NO_SAMPLE_AUGMENTATIONS,
                "image_size": (64, 64),
                "scale_jitter": {
                    "sizes": _SCALE_JITTER_SIZES,
                    "divisible_by": None,
                    "prob": 0.5,
                },
                "mixup": None,
                "copyblend": None,
                "mosaic": None,
            }
        )
        pipeline.set_step(2)
        # The box covers a white rectangle.
        image = np.zeros((80, 100, 3), dtype=np.uint8)
        image[16:48, 50:90] = 255
        item = _get_items()[0]
        item["image"] = image
        item["bboxes"] = np.array([[0.7, 0.4, 0.4, 0.4]])
        for _ in range(20):
            out = pipeline([item])
            np.testing.assert_allclose(
                out["bboxes"][0], [[0.7, 0.4, 0.4, 0.4]], rtol=1e-5
            )
            ys, xs = np.nonzero(out["image"][0, 0].numpy() > 0.5)
            height, width = out["image"].shape[-2:]
            np.testing.assert_allclose(
                [ys.min() / height, (ys.max() + 1) / height], [0.2, 0.6], atol=0.04
            )
            np.testing.assert_allclose(
                [xs.min() / width, (xs.max() + 1) / width], [0.5, 0.9], atol=0.04
            )

    @pytest.mark.parametrize("step", [2, 10])
    def test__call____scale_jitter_copyblend_area_threshold(self, step: int) -> None:
        pipeline = _Pipeline(
            {
                **_NO_SAMPLE_AUGMENTATIONS,
                "image_size": (64, 64),
                "scale_jitter": {
                    "sizes": [(64, 64), (128, 128)],
                    "divisible_by": None,
                    "step_stop": 10,
                },
                "mixup": None,
                "mosaic": None,
                "copyblend": {**_COPYBLEND, "prob": 1.0, "num_objects": 10},
            }
        )
        pipeline.set_step(step)
        item = _get_items()[0]
        # Areas of 64 and 256 pixels at the image size, area_threshold is 100.
        item["bboxes"] = np.array([[0.25, 0.25, 0.125, 0.125], [0.5, 0.5, 0.25, 0.25]])
        item["classes"] = np.array([0, 1], dtype=np.int64)
        for _ in range(5):
            out = pipeline([item, item])
            for classes in out["classes"]:
                assert sorted(classes.tolist()) == [0, 1, 1, 1]


class TestObjectDetectionTransformBboxFilter:
    """The per-sample transform no longer filters by ``min_bbox_size_px``."""

    def test_does_not_drop_sub_min_size_boxes(self) -> None:
        # min_bbox_size_px is only enforced in the collate function now, so a
        # sub-minimum box must survive the per-sample transform untouched.
        transform_args = LTDETRObjectDetectionTrainTransformArgs(
            image_size=_get_image_size(),
            bbox_params=_get_bbox_params(),
            scale_jitter=None,
            mosaic=None,
            min_bbox_size_px=4.0,
        )
        transform_args.resolve_auto(model_init_args={})
        transform = LTDETRObjectDetectionTransform(transform_args)

        # Boxes are normalized to the original 128x128 image.
        bboxes = np.array(
            [
                [0.2, 0.2, 0.3, 0.3],  # ~38x38
                [0.5, 0.5, 0.0001, 0.3],  # ~0x38 -> sub-min width
                [0.8, 0.8, 0.3, 0.0001],  # 38x0 -> sub-min height
                [0.5, 0.5, 0.2, 0.2],  # 25x25
            ],
            dtype=np.float64,
        )
        class_labels = np.array([1, 2, 3, 4], dtype=np.int64)

        tr_input: LTDETRObjectDetectionTransformInput = {
            "image": np.full((128, 128, 3), 127, dtype=np.uint8),
            "bboxes": bboxes,
            "class_labels": class_labels,
        }
        tr_output = transform(tr_input)

        assert tr_output["bboxes"].shape[0] == 4
        assert sorted(tr_output["class_labels"].tolist()) == [1, 2, 3, 4]


class TestObjectDetectionCollateBboxFilter:
    """Behavior tests for the post-batch-transform bbox size filter."""

    def test_filters_sub_min_size_after_resize(self) -> None:
        # Without scale_jitter, filtering still applies using the final
        # (post-resize) image size.
        transform_args = LTDETRObjectDetectionTrainTransformArgs(
            image_size=_get_image_size(),
            bbox_params=_get_bbox_params(),
            scale_jitter=None,
            mosaic=None,
            min_bbox_size_px=4.0,
        )
        transform_args.resolve_auto(model_init_args={})
        collate_fn = LTDETRObjectDetectionCollateFunction(
            split="train",
            transform_args=transform_args,
        )

        sample: ObjectDetectionDatasetItem = {
            "image_path": "img.png",
            "image": np.full((128, 128, 3), 127, dtype=np.uint8),
            "bboxes": np.array(
                [
                    [0.5, 0.5, 0.2, 0.2],
                    [0.2, 0.2, 0.0001, 0.0001],
                    [0.8, 0.8, 0.0001, 0.0001],
                ]
            ),
            "classes": np.array([1, 2, 3], dtype=np.int64),
            "original_size": (128, 128),
        }

        out = collate_fn([sample])

        assert out["bboxes"][0].shape[0] == 1
        assert out["classes"][0].tolist() == [1]  # type: ignore[union-attr]  # numpy fancy-index.

    def test_filters_sub_min_size_after_scale_jitter(self) -> None:
        # After scale_jitter downsamples images to ~480x480, boxes with
        # normalized width/height < 4/480 are dropped.
        transform_args = LTDETRObjectDetectionTrainTransformArgs(
            image_size=_get_image_size(),
            bbox_params=_get_bbox_params(),
            scale_jitter=LTDETRObjectDetectionScaleJitterArgs(
                sizes=[(480, 480)],
                min_scale=None,
                max_scale=None,
                num_scales=None,
                prob=1.0,
                divisible_by=None,
                step_stop=None,
            ),
            mosaic=None,
            min_bbox_size_px=4.0,
        )
        transform_args.resolve_auto(model_init_args={})
        collate_fn = LTDETRObjectDetectionCollateFunction(
            split="train",
            transform_args=transform_args,
        )

        sample: ObjectDetectionDatasetItem = {
            "image_path": "img.png",
            "image": np.full((128, 128, 3), 127, dtype=np.uint8),
            # Valid 25x25 box and two sub-min 1 px boxes after 480 resize.
            "bboxes": np.array(
                [
                    [0.5, 0.5, 0.2, 0.2],
                    [0.2, 0.2, 0.0001, 0.0001],
                    [0.8, 0.8, 0.0001, 0.0001],
                ]
            ),
            "classes": np.array([1, 2, 3], dtype=np.int64),
            "original_size": (128, 128),
        }

        out = collate_fn([sample])

        # Only the 25x25 box stays: 1/480 and 0.01/480 are both below 4 px.
        assert out["bboxes"][0].shape[0] == 1
        assert out["classes"][0].tolist() == [1]  # type: ignore[union-attr]  # numpy fancy-index.


class TestMinBboxSizePxDefaults:
    """The 4 px guard must only be on by default for LT-DETR training."""

    def test_base_args_default_to_disabled(self) -> None:
        assert (
            LTDETRObjectDetectionTransformArgs.model_fields["min_bbox_size_px"].default
            == 0.0
        )

    def test_train_args_default_to_four_pixels(self) -> None:
        transform_args = LTDETRObjectDetectionTrainTransformArgs(
            image_size=_get_image_size(),
            bbox_params=_get_bbox_params(),
        )
        assert transform_args.min_bbox_size_px == 4.0

    def test_val_args_default_to_disabled(self) -> None:
        transform_args = LTDETRObjectDetectionValTransformArgs(
            image_size=_get_image_size(),
            bbox_params=_get_bbox_params(),
        )
        assert transform_args.min_bbox_size_px == 0.0


class TestMixupMosaicProbDefaults:
    """ltdetrv2 (EdgeCrafter) uses a higher mixup/mosaic prob than other LTDETR models."""

    def test_base_train_args_default_to_shared_prob(self) -> None:
        transform_args = LTDETRObjectDetectionTrainTransformArgs(
            image_size=_get_image_size(),
            bbox_params=_get_bbox_params(),
        )
        assert transform_args.mixup is not None
        assert transform_args.mosaic is not None
        assert transform_args.mixup.prob == 0.5
        assert transform_args.mosaic.prob == 0.5

    def test_ltdetrv2_train_args_default_to_higher_prob(self) -> None:
        transform_args = LTDETRv2ObjectDetectionTrainTransformArgs(
            image_size=_get_image_size(),
            bbox_params=_get_bbox_params(),
        )
        assert transform_args.mixup is not None
        assert transform_args.mosaic is not None
        assert transform_args.mixup.prob == 0.75
        assert transform_args.mosaic.prob == 0.75
