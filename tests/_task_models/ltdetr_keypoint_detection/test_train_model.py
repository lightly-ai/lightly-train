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

from lightly_train._data.keypoint_detection_dataset import (
    YOLOKeypointDetectionDataArgs,
)
from lightly_train._metrics.keypoint_detection.task_metric import (
    KeypointDetectionTaskMetricArgs,
)
from lightly_train._metrics.task_metric import TORCHMETRICS_GEQ_1_5
from lightly_train._task_models.ltdetr_keypoint_detection.train_model import (
    LTDETRKeypointDetectionLargeTrainArgs,
    LTDETRKeypointDetectionTrain,
    LTDETRKeypointDetectionTrainArgs,
)
from lightly_train._task_models.ltdetr_keypoint_detection.transforms import (
    LTDETRKeypointDetectionTrainTransformArgs,
    LTDETRKeypointDetectionValTransformArgs,
)
from lightly_train.types import KeypointDetectionBatch

_MODEL_NAME = "_ltdetrv2-pose-test"


def _create_data_args() -> YOLOKeypointDetectionDataArgs:
    return YOLOKeypointDetectionDataArgs(
        path=Path("/tmp/data"),
        train=Path("train") / "images",
        val=Path("val") / "images",
        names={0: "class_0", 1: "class_1"},
        kpt_shape=(3, 3),
    )


def _resolve_model_args(
    model_args: LTDETRKeypointDetectionTrainArgs, total_steps: int = 10_000
) -> LTDETRKeypointDetectionTrainArgs:
    model_args.resolve_auto(
        total_steps=total_steps,
        gradient_accumulation_steps=1,
        num_batches_per_epoch_per_device=100,
        model_name=_MODEL_NAME,
        model_init_args={},
        data_args=_create_data_args(),
    )
    return model_args


def _create_train_model(**model_args: Any) -> LTDETRKeypointDetectionTrain:
    model_init_args = {"image_size": (64, 64)}
    train_transform_args = LTDETRKeypointDetectionTrainTransformArgs(
        image_size=(64, 64)
    )
    train_transform_args.resolve_auto(model_init_args=model_init_args)
    val_transform_args = LTDETRKeypointDetectionValTransformArgs(image_size=(64, 64))
    val_transform_args.resolve_auto(model_init_args=model_init_args)
    return LTDETRKeypointDetectionTrain(
        model_name=_MODEL_NAME,
        model_args=_resolve_model_args(LTDETRKeypointDetectionTrainArgs(**model_args)),
        data_args=_create_data_args(),
        train_transform_args=train_transform_args,
        val_transform_args=val_transform_args,
        load_weights=False,
        metric_args=KeypointDetectionTaskMetricArgs(),
        gradient_accumulation_steps=1,
    )


def _create_batch(num_instances: int = 2) -> KeypointDetectionBatch:
    n = num_instances
    return {
        "image_path": ["a.jpg", "b.jpg"],
        "image": torch.rand(2, 3, 64, 64),
        "bboxes": [torch.full((n, 4), 0.4), torch.zeros(0, 4)],
        "classes": [torch.ones(n, dtype=torch.long), torch.zeros(0, dtype=torch.long)],
        "keypoints": [torch.rand(n, 3, 2), torch.zeros(0, 3, 2)],
        "keypoint_visibility": [
            torch.full((n, 3), 2),
            torch.zeros(0, 3, dtype=torch.long),
        ],
        "areas": [torch.full((n,), 0.1), torch.zeros(0)],
        "original_size": [(640, 480), (100, 200)],
    }


class TestLTDETRKeypointDetectionTrainArgs:
    @pytest.mark.parametrize(
        "total_steps, expected", [(10_000, 500), (1000, 100), (2, 1)]
    )
    def test_resolve_auto__lr_warmup_steps(
        self, total_steps: int, expected: int
    ) -> None:
        model_args = _resolve_model_args(
            LTDETRKeypointDetectionTrainArgs(), total_steps=total_steps
        )

        assert model_args.lr_warmup_steps == expected


@pytest.mark.requires(TORCHMETRICS_GEQ_1_5)
class TestLTDETRKeypointDetectionTrain:
    @pytest.mark.parametrize(
        "model_name, expected",
        [
            ("ltdetrv2-pose-s", LTDETRKeypointDetectionTrainArgs),
            ("ltdetrv2-pose-m", LTDETRKeypointDetectionTrainArgs),
            ("ltdetrv2-pose-l", LTDETRKeypointDetectionLargeTrainArgs),
            ("ltdetrv2-pose-x", LTDETRKeypointDetectionLargeTrainArgs),
        ],
    )
    def test_get_train_model_args_cls(
        self, model_name: str, expected: type[LTDETRKeypointDetectionTrainArgs]
    ) -> None:
        assert LTDETRKeypointDetectionTrain.get_train_model_args_cls(model_name) is (
            expected
        )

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
        assert {"val_loss", "val_loss/loss_oks", "val_metric/map"} <= values.keys()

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
            total_steps=1000, effective_global_batch_size=32
        )

        lrs = {group["name"]: group["initial_lr"] for group in optimizer.param_groups}
        assert lrs == {
            "backbone": pytest.approx(2.5e-5),
            "backbone_no_wd": pytest.approx(2.5e-5),
            "detector": pytest.approx(5e-4),
            "detector_no_wd": pytest.approx(5e-4),
        }
        num_params = sum(len(group["params"]) for group in optimizer.param_groups)
        assert num_params == len(list(train_model.model.parameters()))

    def test_get_optimizer__no_warmup(self) -> None:
        train_model = _create_train_model(lr_warmup_steps=0)

        optimizer, scheduler = train_model.get_optimizer(
            total_steps=1000, effective_global_batch_size=32
        )

        for _ in range(3):
            for group in optimizer.param_groups:
                assert group["lr"] == pytest.approx(group["initial_lr"])
            optimizer.step()
            scheduler.step()
