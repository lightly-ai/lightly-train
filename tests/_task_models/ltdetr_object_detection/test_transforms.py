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

import numpy as np
import pytest
from pydantic import ValidationError

from lightly_train._task_models.ltdetr_object_detection.transforms import (
    DINOv2LTDETRObjectDetectionTrainTransformArgsV2,
    LTDETRObjectDetectionTrainTransformArgs,
    LTDETRv2ObjectDetectionTrainTransformArgs,
)
from lightly_train._transforms.ltdetr_transforms.object_detection import (
    LTDETRObjectDetectionCollateFunction,
    LTDETRObjectDetectionTransform,
    LTDETRObjectDetectionTransformArgs,
)
from lightly_train.types import ObjectDetectionDatasetItem


def _get_effective_sizes(
    transform_args: LTDETRObjectDetectionTransformArgs,
) -> list[tuple[int, int]]:
    collate_fn = LTDETRObjectDetectionCollateFunction(
        split="train", transform_args=transform_args
    )
    assert collate_fn.scale_jitter is not None
    scale_jitter = collate_fn.scale_jitter.transform.transforms[0]
    return list(zip(scale_jitter.heights, scale_jitter.widths))


class TestLTDETRObjectDetectionTrainTransformArgs:
    @pytest.mark.parametrize(
        "transform_args_cls, patch_size, image_size, expected_heights, expected_widths",
        [
            # Default image sizes.
            *[
                (
                    transform_args_cls,
                    patch_size,
                    "auto",
                    [480, 512, 544, 576, 608, *[640] * 20, 672, 704, 736, 768, 800],
                    [480, 512, 544, 576, 608, *[640] * 20, 672, 704, 736, 768, 800],
                )
                for transform_args_cls in (
                    LTDETRObjectDetectionTrainTransformArgs,
                    LTDETRv2ObjectDetectionTrainTransformArgs,
                )
                for patch_size in (16, None)
            ],
            (
                LTDETRObjectDetectionTrainTransformArgs,
                14,
                "auto",
                [476, 504, 532, 588, 616, *[644] * 20, 672, 700, 728, 756, 812],
                [476, 504, 532, 588, 616, *[644] * 20, 672, 700, 728, 756, 812],
            ),
            (
                DINOv2LTDETRObjectDetectionTrainTransformArgsV2,
                14,
                "auto",
                [476, 504, 532, 560, 588, 616]
                + [644] * 20
                + [672, 700, 728, 756, 784, 812],
                [476, 504, 532, 560, 588, 616]
                + [644] * 20
                + [672, 700, 728, 756, 784, 812],
            ),
            # Other image sizes.
            *[
                (
                    LTDETRObjectDetectionTrainTransformArgs,
                    patch_size,
                    (320, 320),
                    [256, 256, 256, 288, 320, *[320] * 20, 320, 352, 384, 384, 384],
                    [256, 256, 256, 288, 320, *[320] * 20, 320, 352, 384, 384, 384],
                )
                for patch_size in (16, None)
            ],
            (
                LTDETRObjectDetectionTrainTransformArgs,
                16,
                (1280, 1280),
                [960, 1024, 1088, 1152, 1216]
                + [1280] * 20
                + [1344, 1408, 1472, 1536, 1600],
                [960, 1024, 1088, 1152, 1216]
                + [1280] * 20
                + [1344, 1408, 1472, 1536, 1600],
            ),
            (
                LTDETRObjectDetectionTrainTransformArgs,
                16,
                (640, 1280),
                [480, 512, 544, 576, 608, *[640] * 20, 672, 704, 736, 768, 800],
                [960, 1024, 1088, 1152, 1216]
                + [1280] * 20
                + [1344, 1408, 1472, 1536, 1600],
            ),
            (
                DINOv2LTDETRObjectDetectionTrainTransformArgsV2,
                14,
                (1288, 644),
                [952, 1008, 1064, 1120, 1176, 1232]
                + [1288] * 20
                + [1344, 1400, 1456, 1512, 1568, 1624],
                [476, 504, 532, 560, 588, 616]
                + [644] * 20
                + [672, 700, 728, 756, 784, 812],
            ),
        ],
    )
    def test_resolve_auto__scale_jitter_sizes(
        self,
        transform_args_cls: type[LTDETRObjectDetectionTransformArgs],
        patch_size: int | None,
        image_size: Any,
        expected_heights: list[int],
        expected_widths: list[int],
    ) -> None:
        transform_args = transform_args_cls(image_size=image_size)  # type: ignore[call-arg]
        transform_args.resolve_auto(model_init_args={"patch_size": patch_size})
        assert _get_effective_sizes(transform_args) == list(
            zip(expected_heights, expected_widths)
        )

    def test_resolve_auto__scale_jitter_small_image_size(self) -> None:
        transform_args = LTDETRObjectDetectionTrainTransformArgs(image_size=(16, 16))
        transform_args.resolve_auto(model_init_args={"patch_size": 16})
        assert set(_get_effective_sizes(transform_args)) == {(32, 32)}

    @pytest.mark.parametrize("patch_size", [14, 16, None])
    @pytest.mark.parametrize("multiple", [1, 7, 100])
    def test_resolve_auto__scale_jitter_base_size_is_image_size(
        self, patch_size: int | None, multiple: int
    ) -> None:
        size = multiple * (32 if patch_size is None else 2 * patch_size)
        transform_args = LTDETRObjectDetectionTrainTransformArgs(
            image_size=(size, size)
        )
        transform_args.resolve_auto(model_init_args={"patch_size": patch_size})
        sizes = _get_effective_sizes(transform_args)
        assert sizes[5:25] == [(size, size)] * 20
        assert min(sizes) > (0, 0)

    @pytest.mark.parametrize(
        "transform_args_cls",
        [
            LTDETRObjectDetectionTrainTransformArgs,
            DINOv2LTDETRObjectDetectionTrainTransformArgsV2,
        ],
    )
    @pytest.mark.parametrize(
        "scale_jitter, expected",
        [
            (
                {"sizes": [(448, 448), (896, 448)], "divisible_by": None},
                [(448, 448), (896, 448)],
            ),
            (
                {
                    "sizes": None,
                    "min_scale": 0.5,
                    "max_scale": 1.5,
                    "num_scales": 3,
                    "divisible_by": None,
                },
                [(640, 640), (1280, 1280), (1920, 1920)],
            ),
        ],
    )
    def test_resolve_auto__scale_jitter_user_values(
        self,
        transform_args_cls: type[LTDETRObjectDetectionTransformArgs],
        scale_jitter: dict[str, Any],
        expected: list[tuple[int, int]],
    ) -> None:
        transform_args = transform_args_cls.model_validate(
            {"image_size": (1280, 1280), "scale_jitter": scale_jitter}
        )
        transform_args.resolve_auto(model_init_args={"patch_size": 16})
        assert transform_args.scale_jitter is not None
        assert transform_args.scale_jitter.sizes == scale_jitter["sizes"]
        assert _get_effective_sizes(transform_args) == expected

    @pytest.mark.parametrize(
        "transform_args_cls",
        [
            LTDETRObjectDetectionTrainTransformArgs,
            LTDETRv2ObjectDetectionTrainTransformArgs,
            DINOv2LTDETRObjectDetectionTrainTransformArgsV2,
        ],
    )
    @pytest.mark.parametrize(
        "image_size, mosaic, expected",
        [
            ((320, 320), {}, 160),
            ((640, 640), {}, 320),
            ((644, 644), {}, 322),
            ((1280, 1280), {}, 640),
            ((640, 1280), {}, 640),
            ((1280, 640), {}, 640),
            ((1280, 1280), {"output_size": 320}, 320),
        ],
    )
    def test_resolve_auto__mosaic_output_size(
        self,
        transform_args_cls: type[LTDETRObjectDetectionTransformArgs],
        image_size: tuple[int, int],
        mosaic: dict[str, Any],
        expected: int,
    ) -> None:
        transform_args = transform_args_cls.model_validate(
            {"image_size": image_size, "mosaic": mosaic, "scale_jitter": None}
        )
        transform_args.resolve_auto(model_init_args={"patch_size": 16})
        transform = LTDETRObjectDetectionTransform(transform_args)
        assert transform._transform_compose.mosaic is not None
        assert transform._transform_compose.mosaic.output_size == expected

    @pytest.mark.parametrize(
        "transform_args, expected",
        [
            ({}, 400),
            ({"image_size": (640, 1280)}, 800),
            ({"scale_jitter": {"sizes": [(320, 320)]}}, 320),
            ({"mosaic": {"output_size": 320}}, 320),
            ({"mosaic": {"max_size": 350}}, 349),
            ({"mosaic": {"max_size": 1000}}, 400),
            ({"resize": {"height": 640, "width": 640}}, 320),
        ],
    )
    def test_resolve_auto__mosaic_output_size_scale_jitter(
        self, transform_args: dict[str, Any], expected: int
    ) -> None:
        args = LTDETRObjectDetectionTrainTransformArgs.model_validate(transform_args)
        args.resolve_auto(model_init_args={"patch_size": 16})
        assert args.mosaic is not None
        assert args.mosaic.output_size == expected

    @pytest.mark.parametrize(
        "transform_args, expected",
        [
            ({}, (800, 800)),
            ({"image_size": (640, 1280)}, (800, 1600)),
            ({"scale_jitter": {"sizes": [(480, 800), (704, 512)]}}, (704, 800)),
            ({"scale_jitter": {"sizes": [(700, 700)]}}, (704, 704)),
            ({"scale_jitter": {"sizes": [(320, 320)]}}, (640, 640)),
            (
                {
                    "scale_jitter": {
                        "sizes": None,
                        "min_scale": 0.5,
                        "max_scale": 1.5,
                        "num_scales": 3,
                    }
                },
                (960, 960),
            ),
            ({"scale_jitter": {"prob": 0.0}}, None),
            ({"scale_jitter": None}, None),
            ({"resize": None}, None),
            ({"resize": {"height": 640, "width": "auto"}}, None),
        ],
    )
    def test_resolve_auto__scale_jitter_max_size(
        self, transform_args: dict[str, Any], expected: tuple[int, int] | None
    ) -> None:
        args = LTDETRObjectDetectionTrainTransformArgs.model_validate(transform_args)
        args.resolve_auto(model_init_args={"patch_size": 16})
        assert args.scale_jitter_max_size == expected
        if args.resize is not None:
            assert (args.resize.height, args.resize.width) == args.image_size

    def test_scale_jitter_max_size__copy(self) -> None:
        args = LTDETRObjectDetectionTrainTransformArgs()
        args.resolve_auto(model_init_args={"patch_size": 16})
        # Dataloader workers can receive a pickled copy.
        assert pickle.loads(pickle.dumps(args)).scale_jitter_max_size == (800, 800)
        assert args.model_copy(deep=True).scale_jitter_max_size == (800, 800)
        # Resolving again has no effect.
        args.resolve_auto(model_init_args={"patch_size": 16})
        assert args.scale_jitter_max_size == (800, 800)

    def test_scale_jitter_max_size__not_configurable(self) -> None:
        with pytest.raises(ValidationError, match="scale_jitter_max_size"):
            LTDETRObjectDetectionTrainTransformArgs.model_validate(
                {"scale_jitter_max_size": (800, 800)}
            )

    def test_resolve_auto__scale_jitter_max_size_dinov2(self) -> None:
        args = DINOv2LTDETRObjectDetectionTrainTransformArgsV2()
        args.resolve_auto(model_init_args={"patch_size": 14})
        assert args.scale_jitter_max_size == (812, 812)
        assert args.mosaic is not None
        assert args.mosaic.output_size == 406

    @pytest.mark.parametrize(
        "mosaic, valid",
        [
            ({"max_size": 641}, True),
            ({"max_size": 640}, False),
            ({"max_size": 512}, False),
            ({"max_size": 512, "output_size": 320}, True),
            ({"max_size": 320, "output_size": 320}, False),
        ],
    )
    @pytest.mark.parametrize("scale_jitter", [{}, None])
    def test_resolve_auto__mosaic_max_size(
        self, mosaic: dict[str, Any], valid: bool, scale_jitter: dict[str, Any] | None
    ) -> None:
        transform_args = LTDETRObjectDetectionTrainTransformArgs.model_validate(
            {"image_size": (1280, 1280), "mosaic": mosaic, "scale_jitter": scale_jitter}
        )
        if valid:
            transform_args.resolve_auto(model_init_args={"patch_size": 16})
        else:
            with pytest.raises(ValueError, match="must be larger than output_size"):
                transform_args.resolve_auto(model_init_args={"patch_size": 16})

    @pytest.mark.parametrize(
        "transform_args_cls, patch_size, default",
        [
            (LTDETRObjectDetectionTrainTransformArgs, 16, 640),
            (LTDETRv2ObjectDetectionTrainTransformArgs, 16, 640),
            (DINOv2LTDETRObjectDetectionTrainTransformArgsV2, 14, 644),
        ],
    )
    @pytest.mark.parametrize(
        "resize, expected",
        [
            (None, (None, None)),
            ({}, (None, None)),
            ({"height": 1120}, (1120, None)),
            ({"height": 1120, "width": 896}, (1120, 896)),
        ],
    )
    def test_resolve_auto__image_size_from_resize(
        self,
        transform_args_cls: type[LTDETRObjectDetectionTransformArgs],
        patch_size: int,
        default: int,
        resize: dict[str, int] | None,
        expected: tuple[int | None, int | None],
    ) -> None:
        if resize is not None:
            resize = {"height": "auto", "width": "auto", **resize}  # type: ignore
        transform_args = transform_args_cls.model_validate({"resize": resize})
        transform_args.resolve_auto(model_init_args={"patch_size": patch_size})
        expected_size = (expected[0] or default, expected[1] or default)
        assert transform_args.image_size == expected_size
        if transform_args.resize is not None:
            resize_args = transform_args.resize
            assert (resize_args.height, resize_args.width) == expected_size

    def test_resolve_auto__image_size_from_resize_over_model(self) -> None:
        transform_args = LTDETRObjectDetectionTrainTransformArgs.model_validate(
            {"resize": {"height": 1024, "width": 1024}}
        )
        transform_args.resolve_auto(
            model_init_args={"patch_size": 16, "image_size": (640, 640)}
        )
        assert transform_args.image_size == (1024, 1024)
        assert max(_get_effective_sizes(transform_args)) == (1280, 1280)

    def test_resolve_auto__collate_batch_sizes(self) -> None:
        transform_args = LTDETRObjectDetectionTrainTransformArgs(
            image_size=(1280, 1280), mixup=None, copyblend=None
        )
        transform_args.resolve_auto(model_init_args={"patch_size": 16})
        collate_fn = LTDETRObjectDetectionCollateFunction(
            split="train", transform_args=transform_args
        )
        item: ObjectDetectionDatasetItem = {
            "image_path": "img.png",
            "image": np.zeros((64, 64, 3), dtype=np.uint8),
            "bboxes": np.array([[0.5, 0.5, 0.5, 0.5]]),
            "classes": np.array([0], dtype=np.int64),
            "original_size": (64, 64),
        }

        # The first two steps always use the largest size.
        collate_fn.set_step(2)
        shapes = [tuple(collate_fn([item, item])["image"].shape) for _ in range(30)]

        expected_sizes = {960, 1024, 1088, 1152, 1216, 1280}
        expected_sizes |= {1344, 1408, 1472, 1536, 1600}
        assert set(shapes) <= {(2, 3, size, size) for size in expected_sizes}
        assert (2, 3, 1280, 1280) in shapes
