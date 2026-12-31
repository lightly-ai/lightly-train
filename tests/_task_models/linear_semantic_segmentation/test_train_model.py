#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

from pathlib import Path

import pytest
import torch
from lightning_fabric import Fabric

from lightly_train._data.mask_semantic_segmentation_dataset import (
    MaskSemanticSegmentationDataArgs,
)
from lightly_train._metrics.semantic_segmentation.task_metric import (
    SemanticSegmentationTaskMetricArgs,
)
from lightly_train._metrics.task_metric import TORCHMETRICS_GEQ_1_5
from lightly_train._task_models.linear_semantic_segmentation.train_model import (
    LinearSemanticSegmentationTrain,
    LinearSemanticSegmentationTrainArgs,
)
from lightly_train._task_models.linear_semantic_segmentation.transforms import (
    LinearSemanticSegmentationTrainTransformArgs,
    LinearSemanticSegmentationValTransformArgs,
)
from lightly_train._transforms.transform import NormalizeArgs
from lightly_train._visualize import semantic_segmentation
from lightly_train.types import MaskSemanticSegmentationBatch


class TestLinearSemanticSegmentationTrain:
    @pytest.mark.requires(TORCHMETRICS_GEQ_1_5)
    def test_validation_step__visualization_pred_masks(self) -> None:
        train_model = _create_train_model()
        train_model.eval()
        # More images than are drawn, with different shapes.
        sizes = [(64, 64), (64, 96), (96, 64), (64, 64), (64, 64)]
        images = [torch.randn(3, *size) for size in sizes]
        batch: MaskSemanticSegmentationBatch = {
            "image_path": [f"{i}.jpg" for i in range(len(sizes))],
            "image": images,
            "mask": [torch.randint(0, 3, size) for size in sizes],
            "binary_masks": [],
        }

        with torch.no_grad():
            result = train_model.validation_step(
                fabric=Fabric(accelerator="cpu", devices=1), batch=batch, step=0
            )
            crops, origins = train_model.model.tile(images)
            logits = train_model.model.untile(
                crop_logits=train_model.model.forward_train(torch.stack(crops)),
                origins=origins,
                image_sizes=sizes,
            )

        visualization = result.visualization
        assert isinstance(
            visualization,
            semantic_segmentation.SemanticSegmentationTaskStepVisualization,
        )
        # Only the class of every pixel is kept and only for the images that are drawn.
        assert visualization.pred_masks is not None
        assert len(visualization.pred_masks) == train_model.viz_max_images == 4
        for pred_mask, image_logits in zip(visualization.pred_masks, logits):
            assert torch.equal(pred_mask, image_logits.argmax(dim=0))
        assert result.create_prediction_image() is not None


def _create_train_model() -> LinearSemanticSegmentationTrain:
    data_args = MaskSemanticSegmentationDataArgs(
        train={"images": Path("train/images"), "masks": Path("train/masks")},  # type: ignore[arg-type]
        val={"images": Path("val/images"), "masks": Path("val/masks")},  # type: ignore[arg-type]
        classes={0: "background", 1: "car", 2: "road"},  # type: ignore[dict-item]
    )
    normalize = NormalizeArgs()
    return LinearSemanticSegmentationTrain(
        model_name="dinov3/vitt16-notpretrained-linear",
        model_args=LinearSemanticSegmentationTrainArgs(drop_path_rate=0.0),
        data_args=data_args,
        train_transform_args=LinearSemanticSegmentationTrainTransformArgs(
            ignore_index=data_args.ignore_index,
            image_size=(64, 64),
            normalize=normalize,
        ),
        val_transform_args=LinearSemanticSegmentationValTransformArgs(
            ignore_index=data_args.ignore_index,
            image_size=(64, 64),
            normalize=normalize,
        ),
        load_weights=False,
        metric_args=SemanticSegmentationTaskMetricArgs(),
        gradient_accumulation_steps=1,
    )
