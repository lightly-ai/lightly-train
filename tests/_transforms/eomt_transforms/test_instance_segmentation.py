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

from lightly_train._task_models.dinov3_eomt_instance_segmentation.transforms import (
    DINOv3EoMTInstanceSegmentationTrainTransformArgs,
)
from lightly_train._transforms.albumentations_helpers import ALBUMENTATIONS_GEQ_2_0_0
from lightly_train._transforms.eomt_transforms.instance_segmentation import (
    EoMTInstanceSegmentationTransform,
)

from ... import helpers


class TestEoMTInstanceSegmentationTransform:
    @pytest.mark.requires(ALBUMENTATIONS_GEQ_2_0_0)
    def test__call__workers(self) -> None:
        args = DINOv3EoMTInstanceSegmentationTrainTransformArgs(image_size=(32, 32))
        args.resolve_auto(model_init_args={})
        args.resolve_incompatible()
        outputs = helpers.transform_in_workers(
            EoMTInstanceSegmentationTransform(args),
            input={
                "image": np.random.randint(0, 255, size=(32, 32, 3), dtype=np.uint8),
                "binary_masks": np.ones((1, 32, 32), dtype=np.uint8),
                "bboxes": np.array([[0.5, 0.5, 1.0, 1.0]]),
                "class_labels": np.array([0]),
            },
        )
        helpers.assert_all_different(
            [[out["image"].sum().item() for out in worker] for worker in outputs]
        )
