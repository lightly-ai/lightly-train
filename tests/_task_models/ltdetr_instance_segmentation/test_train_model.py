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

from lightly_train._data.instance_segmentation_dataset import (
    YOLOInstanceSegmentationDataArgs,
)
from lightly_train._metrics.instance_segmentation.task_metric import (
    InstanceSegmentationTaskMetricArgs,
)
from lightly_train._metrics.task_metric import TORCHMETRICS_GEQ_1_5
from lightly_train._task_models.ltdetr_instance_segmentation.train_model import (
    LTDETRInstanceSegmentationTrain,
    LTDETRInstanceSegmentationTrainArgs,
)
from lightly_train._task_models.ltdetr_instance_segmentation.transforms import (
    LTDETRInstanceSegmentationTrainTransformArgs,
    LTDETRInstanceSegmentationValTransformArgs,
)
from lightly_train._visualize import instance_segmentation
from lightly_train.types import InstanceSegmentationBatch


class TestLTDETRInstanceSegmentationTrain:
    @pytest.mark.requires(TORCHMETRICS_GEQ_1_5)
    def test_validation_step__visualization_predictions_are_dicts(self) -> None:
        train_model = _create_train_model()
        train_model.eval()
        fabric = Fabric(accelerator="cpu", devices=1)
        masks = torch.zeros(1, 224, 224, dtype=torch.bool)
        masks[:, 90:134, 90:134] = True
        batch: InstanceSegmentationBatch = {
            "image_path": ["a.jpg"],
            "image": torch.rand(1, 3, 224, 224),
            "binary_masks": [{"masks": masks, "labels": torch.tensor([1])}],
            "bboxes": [torch.tensor([[0.5, 0.5, 0.2, 0.2]])],
            "classes": [torch.tensor([1])],
        }

        result = train_model.validation_step(fabric=fabric, batch=batch, step=0)

        assert isinstance(
            result.visualization,
            instance_segmentation.InstanceSegmentationTaskStepVisualization,
        )
        assert result.visualization.predictions is not None
        assert [type(p) for p in result.visualization.predictions] == [dict]
        assert result.create_prediction_image() is not None

    def test_get_optimizer__linear_without_warmup(self) -> None:
        train_model = _create_train_model()
        train_model.model_args.scheduler_name = "linear"
        train_model.model_args.lr_warmup_steps = 0
        optimizer, scheduler = train_model.get_optimizer(
            total_steps=1000,
            effective_global_batch_size=16,
        )

        for _ in range(3):
            for group in optimizer.param_groups:
                assert group["lr"] == pytest.approx(group["initial_lr"])
            optimizer.step()
            scheduler.step()


def _create_train_model() -> LTDETRInstanceSegmentationTrain:
    model_name = "edgecrafter/_ecvittest-ltdetr-seg"
    model_init_args = {"image_size": (224, 224)}
    data_args = YOLOInstanceSegmentationDataArgs(
        path=Path("/tmp/data"),
        train=Path("train") / "images",
        val=Path("val") / "images",
        names={0: "class_0", 1: "class_1"},
    )
    model_args = LTDETRInstanceSegmentationTrainArgs()
    model_args.resolve_auto(
        total_steps=1000,
        gradient_accumulation_steps=1,
        num_batches_per_epoch_per_device=100,
        model_name=model_name,
        model_init_args=model_init_args,
        data_args=data_args,
    )
    train_transform_args = LTDETRInstanceSegmentationTrainTransformArgs()
    train_transform_args.resolve_auto(model_init_args=model_init_args)
    val_transform_args = LTDETRInstanceSegmentationValTransformArgs()
    val_transform_args.resolve_auto(model_init_args=model_init_args)
    return LTDETRInstanceSegmentationTrain(
        model_name=model_name,
        model_args=model_args,
        data_args=data_args,
        train_transform_args=train_transform_args,
        val_transform_args=val_transform_args,
        load_weights=False,
        metric_args=InstanceSegmentationTaskMetricArgs(),
        gradient_accumulation_steps=1,
    )
