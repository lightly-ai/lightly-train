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

from lightly_train._task_models.dinov3_eomt_semantic_segmentation.transforms import (
    DINOv3EoMTSemanticSegmentationTrainTransformArgs,
)
from lightly_train._transforms.albumentations_helpers import ALBUMENTATIONS_GEQ_2_0_0
from lightly_train._transforms.eomt_transforms.semantic_segmentation import (
    EoMTSemanticSegmentationTransform,
)

from ... import helpers


class TestEoMTSemanticSegmentationTransform:
    @pytest.mark.requires(ALBUMENTATIONS_GEQ_2_0_0)
    def test__call__workers(self) -> None:
        args = DINOv3EoMTSemanticSegmentationTrainTransformArgs(
            ignore_index=-100, image_size=(32, 32)
        )
        args.resolve_auto(model_init_args={})
        args.resolve_incompatible()
        outputs = helpers.transform_in_workers(
            EoMTSemanticSegmentationTransform(args),
            input={
                "image": np.random.randint(0, 255, size=(32, 32, 3), dtype=np.uint8),
                "mask": np.zeros((32, 32), dtype=np.uint8),
            },
        )
        helpers.assert_all_different(
            [[out["image"].sum().item() for out in worker] for worker in outputs]
        )
