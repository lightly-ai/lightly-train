#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

from typing import Any

import pytest

from lightly_train._task_models.picodet_object_detection.transforms import (
    PicoDetObjectDetectionTrainTransformArgs,
)
from lightly_train._transforms.ltdetr_transforms.object_detection import (
    LTDETRObjectDetectionCollateFunction,
)


class TestPicoDetObjectDetectionTrainTransformArgs:
    @pytest.mark.parametrize(
        "image_size, scale_jitter, expected",
        [
            (
                "auto",
                {},
                [(352, 352), (384, 384), (416, 416), (448, 448), (480, 480)],
            ),
            (
                (320, 320),
                {},
                [(256, 256), (288, 288), (320, 320), (352, 352), (384, 384)],
            ),
            (
                (640, 640),
                {},
                [(576, 576), (608, 608), (640, 640), (672, 672), (704, 704)],
            ),
            (
                (640, 1280),
                {},
                [(576, 1216), (608, 1248), (640, 1280), (672, 1312), (704, 1344)],
            ),
            ((64, 64), {}, [(32, 32), (32, 32), (64, 64), (96, 96), (128, 128)]),
            ((640, 640), {"sizes": [(320, 640)]}, [(320, 640)]),
            (
                (640, 640),
                {"sizes": None, "min_scale": 0.5, "max_scale": 1.5, "num_scales": 3},
                [(320, 320), (640, 640), (960, 960)],
            ),
        ],
    )
    def test_resolve_auto__scale_jitter_sizes(
        self,
        image_size: Any,
        scale_jitter: dict[str, Any],
        expected: list[tuple[int, int]],
    ) -> None:
        transform_args = PicoDetObjectDetectionTrainTransformArgs.model_validate(
            {"image_size": image_size, "scale_jitter": scale_jitter}
        )
        transform_args.resolve_auto(model_init_args={"model_name": "picodet/s-416"})
        assert transform_args.scale_jitter is not None
        assert transform_args.scale_jitter.divisible_by == 32
        collate_fn = LTDETRObjectDetectionCollateFunction(
            split="train", transform_args=transform_args
        )
        assert collate_fn.scale_jitter is not None
        scale_jitter_transform = collate_fn.scale_jitter.transform.transforms[0]
        assert (
            list(zip(scale_jitter_transform.heights, scale_jitter_transform.widths))
            == expected
        )

    def test_resolve_auto__scale_jitter_max_size(self) -> None:
        transform_args = PicoDetObjectDetectionTrainTransformArgs()
        transform_args.resolve_auto(model_init_args={"model_name": "picodet/s-416"})
        assert transform_args.scale_jitter_max_size == (480, 480)
        assert transform_args.resize is not None
        assert transform_args.resize.height == 416
        assert transform_args.resize.width == 416

    def test_resolve_auto__image_size_from_resize(self) -> None:
        transform_args = PicoDetObjectDetectionTrainTransformArgs.model_validate(
            {"resize": {"height": 640, "width": "auto"}}
        )
        transform_args.resolve_auto(model_init_args={"model_name": "picodet/s-416"})
        assert transform_args.image_size == (640, 416)
        assert transform_args.resize is not None
        assert transform_args.resize.width == 416
