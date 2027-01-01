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

from lightly_train._task_models.ltdetr_instance_segmentation.transforms import (
    LTDETRInstanceSegmentationTrainTransformArgs,
)
from lightly_train._transforms.ltdetr_transforms.instance_segmentation import (
    LTDETRInstanceSegmentationTransform,
)


class TestLTDETRInstanceSegmentationTrainTransformArgs:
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
        transform_args = LTDETRInstanceSegmentationTrainTransformArgs.model_validate(
            {"image_size": image_size, "mosaic": mosaic}
        )
        transform_args.resolve_auto(model_init_args={"patch_size": 16})
        transform = LTDETRInstanceSegmentationTransform(transform_args)
        assert transform._transform_compose.mosaic is not None
        assert transform._transform_compose.mosaic.output_size == expected

    def test_resolve_step_schedule(self) -> None:
        transform_args = LTDETRInstanceSegmentationTrainTransformArgs()
        transform_args.resolve_step_schedule(
            total_steps=1000,
            num_batches_per_epoch_per_device=10,
            gradient_accumulation_steps=1,
        )
        for args in (transform_args.mosaic, transform_args.mixup):
            assert args is not None
            assert (args.step_start, args.step_stop) == (40, 510)
