#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pytest
import torch
from pytest_mock import MockerFixture
from torch import Tensor

from lightly_train._export.export_tensorrt import (
    TensorRTExportMixin,
    TensorRTExportPolicy,
)
from lightly_train._task_models.task_model import TaskModel
from lightly_train._task_models.task_model_io import (
    BaseModelOutput,
    ModelInputSpec,
    TensorSpec,
)


@dataclass
class _Output(BaseModelOutput):
    scores: Tensor


class _Model(TaskModel, TensorRTExportMixin):
    def __init__(self) -> None:
        super().__init__(init_args=locals())
        self.weight = torch.nn.Parameter(torch.ones(()))

    @property
    def model_input_spec(self) -> ModelInputSpec:
        return ModelInputSpec(
            input_specs={
                "images": TensorSpec(
                    shape=(3, 8, 8), dtype=torch.float32, is_batched=True
                )
            },
            input_dynamic_shapes={
                "images": (
                    torch.export.Dim("batch", min=1, max=8),
                    torch.export.Dim.STATIC,
                    torch.export.Dim.STATIC,
                    torch.export.Dim.STATIC,
                )
            },
        )

    def deploy(self) -> _Model:
        return self

    def forward(self, images: Tensor) -> _Output:
        return _Output(scores=images.mean(dim=(1, 2, 3)) * self.weight)

    def verify_onnx_export_outputs(
        self, *, torch_outputs: BaseModelOutput, onnx_outputs: BaseModelOutput
    ) -> None:
        pass

    def tensorrt_export_policy(
        self, precision: Literal["fp32", "fp16"]
    ) -> TensorRTExportPolicy:
        return TensorRTExportPolicy(strongly_typed=False, fp32_attention_scores=False)


class _StronglyTypedFP16Model(_Model):
    def tensorrt_export_policy(
        self, precision: Literal["fp32", "fp16"]
    ) -> TensorRTExportPolicy:
        return TensorRTExportPolicy(
            strongly_typed=precision == "fp16", fp32_attention_scores=False
        )


class _ModelWithoutPolicy(TaskModel, TensorRTExportMixin):
    model_input_spec = _Model.model_input_spec
    verify_onnx_export_outputs = _Model.verify_onnx_export_outputs


class TestTensorRTExportMixin:
    def test_tensorrt_export_policy__is_abstract(self) -> None:
        with pytest.raises(TypeError, match="tensorrt_export_policy"):
            _ModelWithoutPolicy(init_args={})  # type: ignore[abstract]

    def test_export_tensorrt__forwards_arguments(
        self, tmp_path: Path, mocker: MockerFixture
    ) -> None:
        export = mocker.patch(
            "lightly_train._export.export_tensorrt.tensorrt_helpers.export_tensorrt"
        )
        model = _Model()

        model.export_tensorrt(
            tmp_path / "model.engine",
            max_batchsize=8,
            opt_batchsize=4,
            min_batchsize=2,
            verbose=True,
        )

        export.assert_called_once_with(
            export_onnx_fn=model.export_onnx,
            out=tmp_path / "model.engine",
            precision="fp32",
            model_dtype=torch.float32,
            onnx_args={"precision": "fp32"},
            max_batchsize=8,
            opt_batchsize=4,
            min_batchsize=2,
            fp32_attention_scores=False,
            strongly_typed=False,
            verbose=True,
        )

    def test_export_tensorrt__defaults_onnx_precision(
        self, tmp_path: Path, mocker: MockerFixture
    ) -> None:
        export = mocker.patch(
            "lightly_train._export.export_tensorrt.tensorrt_helpers.export_tensorrt"
        )
        model = _Model()
        onnx_args = {"verify": False}

        model.export_tensorrt(
            tmp_path / "model.engine", precision="fp16", onnx_args=onnx_args
        )
        model.export_tensorrt(
            tmp_path / "model.engine",
            precision="fp16",
            onnx_args={"precision": "fp32"},
        )

        assert export.call_args_list[0].kwargs["onnx_args"] == {
            "verify": False,
            "precision": "fp16",
        }
        assert export.call_args_list[1].kwargs["onnx_args"] == {"precision": "fp32"}
        assert onnx_args == {"verify": False}

    def test_export_tensorrt__uses_policy(
        self, tmp_path: Path, mocker: MockerFixture
    ) -> None:
        export = mocker.patch(
            "lightly_train._export.export_tensorrt.tensorrt_helpers.export_tensorrt"
        )
        model = _StronglyTypedFP16Model()

        model.export_tensorrt(tmp_path / "model.engine", precision="fp32")
        model.export_tensorrt(tmp_path / "model.engine", precision="fp16")

        assert export.call_args_list[0].kwargs["strongly_typed"] is False
        assert export.call_args_list[1].kwargs["strongly_typed"] is True
