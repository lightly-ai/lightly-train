#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch
from lightning_fabric import Fabric

from lightly_train._data.yolo_oriented_object_detection_dataset import (
    YOLOOrientedObjectDetectionDataArgs,
)
from lightly_train._metrics.oriented_object_detection.task_metric import (
    OrientedObjectDetectionTaskMetricArgs,
)
from lightly_train._metrics.task_metric import TORCHMETRICS_GEQ_1_5
from lightly_train._task_models.ltdetr_oriented_object_detection.train_model import (
    LTDETROrientedObjectDetectionTrain,
    LTDETROrientedObjectDetectionTrainArgs,
)
from lightly_train._task_models.ltdetr_oriented_object_detection.transforms import (
    LTDETROrientedObjectDetectionTrainTransformArgs,
    LTDETROrientedObjectDetectionValTransformArgs,
)
from lightly_train.types import OrientedObjectDetectionBatch

_MODEL_NAME = "dinov3/vitt16-notpretrained-ltdetr-obb"


def _create_data_args() -> YOLOOrientedObjectDetectionDataArgs:
    return YOLOOrientedObjectDetectionDataArgs(
        path=Path("/tmp/data"),
        train=Path("train") / "images",
        val=Path("val") / "images",
        names={0: "class_0", 1: "class_1"},
    )


def _resolve_model_args(
    model_args: LTDETROrientedObjectDetectionTrainArgs, total_steps: int = 10_000
) -> LTDETROrientedObjectDetectionTrainArgs:
    model_args.resolve_auto(
        total_steps=total_steps,
        gradient_accumulation_steps=1,
        num_batches_per_epoch_per_device=100,
        model_name=_MODEL_NAME,
        model_init_args={},
        data_args=_create_data_args(),
    )
    return model_args


def _create_train_model(**model_args: Any) -> LTDETROrientedObjectDetectionTrain:
    model_init_args = {"image_size": (64, 64)}
    train_transform_args = LTDETROrientedObjectDetectionTrainTransformArgs(
        image_size=(64, 64)
    )
    train_transform_args.resolve_auto(model_init_args=model_init_args)
    val_transform_args = LTDETROrientedObjectDetectionValTransformArgs(
        image_size=(64, 64)
    )
    val_transform_args.resolve_auto(model_init_args=model_init_args)
    return LTDETROrientedObjectDetectionTrain(
        model_name=_MODEL_NAME,
        model_args=_resolve_model_args(
            LTDETROrientedObjectDetectionTrainArgs(**model_args)
        ),
        data_args=_create_data_args(),
        train_transform_args=train_transform_args,
        val_transform_args=val_transform_args,
        load_weights=False,
        metric_args=OrientedObjectDetectionTaskMetricArgs(),
        gradient_accumulation_steps=1,
    )


def _create_batch(num_instances: int = 2) -> OrientedObjectDetectionBatch:
    n = num_instances
    return {
        "image_path": ["a.jpg", "b.jpg"],
        "image": torch.rand(2, 3, 64, 64),
        "bboxes": [
            torch.tensor([[30.0, 40.0, 20.0, 10.0, 0.5]]).repeat(n, 1),
            torch.zeros(0, 5),
        ],
        "classes": [torch.ones(n, dtype=torch.long), torch.zeros(0, dtype=torch.long)],
        "original_size": [(640, 480), (100, 200)],
    }


class TestLTDETROrientedObjectDetectionTrainArgs:
    def test_resolve_auto(self) -> None:
        model_args = _resolve_model_args(LTDETROrientedObjectDetectionTrainArgs())

        # 100 epochs with 100 steps each.
        assert model_args.patch_size == 16
        assert model_args.lr_warmup_steps == 400
        assert model_args.scheduler_flat_steps == 5400
        assert model_args.scheduler_no_aug_steps == 1200

    def test_resolve_auto__keeps_user_values(self) -> None:
        model_args = _resolve_model_args(
            LTDETROrientedObjectDetectionTrainArgs(
                lr_warmup_steps=1, scheduler_flat_steps=2, scheduler_no_aug_steps=3
            )
        )

        assert model_args.lr_warmup_steps == 1
        assert model_args.scheduler_flat_steps == 2
        assert model_args.scheduler_no_aug_steps == 3


@pytest.mark.requires(TORCHMETRICS_GEQ_1_5)
class TestLTDETROrientedObjectDetectionTrain:
    # Batches without instances must not break training with DDP.
    @pytest.mark.parametrize("num_instances", [2, 0])
    def test_training_step(self, num_instances: int) -> None:
        train_model = _create_train_model()
        train_model.set_train_mode()

        result = train_model.training_step(
            fabric=Fabric(accelerator="cpu", devices=1),
            batch=_create_batch(num_instances),
            step=0,
        )
        result.loss.backward()  # type: ignore[no-untyped-call]

        assert result.loss.isfinite()
        assert [
            name
            for name, parameter in train_model.model.named_parameters()
            if parameter.requires_grad and parameter.grad is None
        ] == []

    def test_validation_step(self) -> None:
        train_model = _create_train_model()
        train_model.eval()

        result = train_model.validation_step(
            fabric=Fabric(accelerator="cpu", devices=1), batch=_create_batch(), step=0
        )

        assert result.loss.isfinite()
        assert result.create_label_image() is not None
        assert result.create_prediction_image() is not None
        values = train_model.val_metrics.compute_aggregated_values().metric_values
        assert {"val_loss", "val_loss/loss_kld", "val_metric/map"} <= values.keys()

    def test_load_train_state_dict__ema_weights(self) -> None:
        source = _create_train_model()
        assert source.ema_model is not None
        with torch.no_grad():
            for parameter in source.ema_model.model.parameters():
                parameter.fill_(0.5)
        train_model = _create_train_model()

        train_model.load_train_state_dict(source.get_export_state_dict())

        assert train_model.ema_model is not None
        for model in (train_model.model, train_model.ema_model.model):
            assert all((p == 0.5).all() for p in model.parameters())

    def test_get_optimizer(self) -> None:
        train_model = _create_train_model()

        optimizer, _ = train_model.get_optimizer(
            total_steps=10_000, effective_global_batch_size=16
        )

        lrs = {group["name"]: group["initial_lr"] for group in optimizer.param_groups}
        assert lrs == {
            "backbone": pytest.approx(8e-6),
            "backbone_no_wd": pytest.approx(8e-6),
            "detector": pytest.approx(8e-5),
            "detector_no_wd": pytest.approx(8e-5),
        }
        num_params = sum(len(group["params"]) for group in optimizer.param_groups)
        assert num_params == len(list(train_model.model.parameters()))
