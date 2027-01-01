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
from typing import Any, Literal

import pytest
import torch
from pytest_mock import MockerFixture
from torch import Tensor

from lightly_train._export import export_tensorrt
from lightly_train._export.export_tensorrt import (
    TensorRTExportMixin,
    TensorRTExportPolicy,
    TensorRTInt8Policy,
)
from lightly_train._export.onnx_helpers import TORCH_DIM_HINTS_AVAILABLE
from lightly_train._task_models.task_model import TaskModel
from lightly_train._task_models.task_model_io import (
    BaseModelOutput,
    ModelInputSpec,
    TensorSpec,
)
from lightly_train.types import PathLike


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

    def verify_export_outputs(
        self, *, torch_outputs: BaseModelOutput, exported_outputs: BaseModelOutput
    ) -> None:
        assert isinstance(torch_outputs, _Output)
        assert isinstance(exported_outputs, _Output)
        torch.testing.assert_close(torch_outputs.scores, exported_outputs.scores)

    def tensorrt_export_policy(
        self, precision: Literal["fp32", "fp16"]
    ) -> TensorRTExportPolicy:
        return TensorRTExportPolicy(strongly_typed=False, fp32_attention_scores=False)

    def tensorrt_int8_policy(self) -> TensorRTInt8Policy:
        return TensorRTInt8Policy(float_modules=("head",), smooth_quant=True)

    def preprocess_calibration_image(self, image: PathLike) -> dict[str, Tensor]:
        return {"images": torch.rand(1, 3, 8, 8)}


class _StronglyTypedFP16Model(_Model):
    def tensorrt_export_policy(
        self, precision: Literal["fp32", "fp16"]
    ) -> TensorRTExportPolicy:
        return TensorRTExportPolicy(
            strongly_typed=precision == "fp16", fp32_attention_scores=False
        )


class _InaccurateInt8Model(_Model):
    def tensorrt_int8_policy(self) -> TensorRTInt8Policy:
        return TensorRTInt8Policy(accurate=False)


class _ModelWithoutPolicy(TaskModel, TensorRTExportMixin):
    model_input_spec = _Model.model_input_spec
    verify_export_outputs = _Model.verify_export_outputs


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
            verify=False,
        )

        export.assert_called_once_with(
            export_onnx_fn=model.export_onnx,
            out=tmp_path / "model.engine",
            precision="fp32",
            model_dtype=torch.float32,
            onnx_args={"precision": "fp32", "verify": False},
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
        onnx_args = {"simplify": False}

        model.export_tensorrt(
            tmp_path / "model.engine",
            precision="fp16",
            onnx_args=onnx_args,
            verify=False,
        )
        model.export_tensorrt(
            tmp_path / "model.engine",
            precision="fp16",
            onnx_args={"precision": "fp32"},
            verify=False,
        )

        assert export.call_args_list[0].kwargs["onnx_args"]["precision"] == "fp16"
        assert export.call_args_list[1].kwargs["onnx_args"]["precision"] == "fp32"
        assert onnx_args == {"simplify": False}

    def test_export_tensorrt__uses_policy(
        self, tmp_path: Path, mocker: MockerFixture
    ) -> None:
        export = mocker.patch(
            "lightly_train._export.export_tensorrt.tensorrt_helpers.export_tensorrt"
        )
        model = _StronglyTypedFP16Model()

        model.export_tensorrt(tmp_path / "model.engine", precision="fp32", verify=False)
        model.export_tensorrt(tmp_path / "model.engine", precision="fp16", verify=False)

        assert export.call_args_list[0].kwargs["strongly_typed"] is False
        assert export.call_args_list[1].kwargs["strongly_typed"] is True

    @pytest.mark.parametrize(
        ("onnx_args", "expected_batch_size"),
        [
            (None, 1),
            ({"dynamic_batch_size": False}, 1),
            ({"dynamic_batch_size": False, "batch_size": 3}, 3),
        ],
    )
    def test_export_tensorrt__int8(
        self,
        tmp_path: Path,
        mocker: MockerFixture,
        onnx_args: dict[str, Any] | None,
        expected_batch_size: int,
    ) -> None:
        export = mocker.patch(
            "lightly_train._export.export_tensorrt.tensorrt_helpers.export_tensorrt"
        )
        quantize = mocker.patch(
            "lightly_train._export.export_tensorrt.onnx_quantization.quantize_onnx"
        )
        image = tmp_path / "image.jpg"
        image.touch()

        _Model().export_tensorrt(
            tmp_path / "model.engine",
            precision="int8",
            calibration_data=image,
            onnx_args=onnx_args,
            verify=False,
        )

        kwargs = export.call_args.kwargs
        assert kwargs["precision"] == "int8"
        assert kwargs["onnx_args"]["precision"] == "fp32"
        assert kwargs["strongly_typed"] is False
        assert kwargs["fp32_attention_scores"] is False
        verify_inputs = kwargs["export_onnx_fn"].keywords["int8_verify_inputs"]
        assert verify_inputs["images"].shape == (expected_batch_size, 3, 8, 8)
        kwargs["export_onnx_fn"].keywords["quantize"](tmp_path / "model.onnx", {})
        inputs = quantize.call_args.kwargs["get_inputs"](image)
        assert inputs["images"].shape == (expected_batch_size, 3, 8, 8)

    def test_export_tensorrt__int8_strongly_typed_fp16_model(
        self, tmp_path: Path, mocker: MockerFixture
    ) -> None:
        export = mocker.patch(
            "lightly_train._export.export_tensorrt.tensorrt_helpers.export_tensorrt"
        )
        image = tmp_path / "image.jpg"
        image.touch()
        _StronglyTypedFP16Model().export_tensorrt(
            tmp_path / "model.engine",
            precision="int8",
            calibration_data=image,
            verify=False,
        )
        assert export.call_args.kwargs["strongly_typed"] is False
        assert export.call_args.kwargs["fp32_attention_scores"] is True

    @pytest.mark.parametrize(
        ("kwargs", "expected_float_modules", "expected_smooth_quant"),
        [
            ({}, ("head",), True),
            ({"float_modules": ["a"], "smooth_quant": False}, ["a"], False),
            ({"float_modules": []}, [], True),
        ],
    )
    def test_export_tensorrt__int8_settings(
        self,
        tmp_path: Path,
        mocker: MockerFixture,
        kwargs: dict[str, Any],
        expected_float_modules: Any,
        expected_smooth_quant: bool,
    ) -> None:
        export = mocker.patch(
            "lightly_train._export.export_tensorrt.tensorrt_helpers.export_tensorrt"
        )
        quantize = mocker.patch(
            "lightly_train._export.export_tensorrt.onnx_quantization.quantize_onnx"
        )
        image = tmp_path / "image.jpg"
        image.touch()
        _Model().export_tensorrt(
            tmp_path / "model.engine",
            precision="int8",
            calibration_data=image,
            verify=False,
            **kwargs,
        )
        export_onnx_fn = export.call_args.kwargs["export_onnx_fn"]
        export_onnx_fn.keywords["quantize"](tmp_path / "model.onnx", {})
        assert quantize.call_args.kwargs["float_modules"] == expected_float_modules
        assert quantize.call_args.kwargs["smooth_quant"] is expected_smooth_quant

    def test_export_tensorrt__int8_inaccurate_model(
        self, tmp_path: Path, mocker: MockerFixture
    ) -> None:
        mocker.patch(
            "lightly_train._export.export_tensorrt.tensorrt_helpers.export_tensorrt"
        )
        warning = mocker.spy(export_tensorrt.logger, "warning")
        image = tmp_path / "image.jpg"
        image.touch()
        _InaccurateInt8Model().export_tensorrt(
            tmp_path / "model.engine",
            precision="int8",
            calibration_data=image,
            verify=False,
        )
        warning.assert_called_once()
        assert "can reduce the accuracy" in warning.call_args.args[0]

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"precision": "int8"}, "requires calibration_data"),
            ({"calibration_data": "."}, "calibration_data is only supported"),
            ({"float_modules": ["head"]}, "float_modules is only supported"),
            ({"smooth_quant": True}, "smooth_quant is only supported"),
            (
                {
                    "precision": "int8",
                    "calibration_data": ".",
                    "onnx_args": {"precision": "fp16"},
                },
                "requires an fp32 ONNX model",
            ),
        ],
    )
    def test_export_tensorrt__int8_invalid_args(
        self,
        tmp_path: Path,
        kwargs: dict[str, Any],
        match: str,
    ) -> None:
        with pytest.raises(ValueError, match=match):
            _Model().export_tensorrt(tmp_path / "model.engine", **kwargs)

    @pytest.mark.parametrize(
        ("verify", "onnx_args", "expected_onnx_verify"),
        [
            pytest.param(
                True,
                None,
                True,
                marks=pytest.mark.requires(TORCH_DIM_HINTS_AVAILABLE),
            ),
            (False, None, False),
            pytest.param(
                True,
                {"verify": False},
                False,
                marks=pytest.mark.requires(TORCH_DIM_HINTS_AVAILABLE),
            ),
            (False, {"verify": True}, True),
        ],
    )
    def test_export_tensorrt__verify(
        self,
        tmp_path: Path,
        mocker: MockerFixture,
        verify: bool,
        onnx_args: dict[str, Any] | None,
        expected_onnx_verify: bool,
    ) -> None:
        export = mocker.patch(
            "lightly_train._export.export_tensorrt.tensorrt_helpers.export_tensorrt"
        )
        run_engine = mocker.patch(
            "lightly_train._export.export_tensorrt.tensorrt_helpers.run_tensorrt_engine",
            side_effect=_run_model,
        )

        _Model().export_tensorrt(
            tmp_path / "model.engine", onnx_args=onnx_args, verify=verify
        )

        assert export.call_args.kwargs["onnx_args"]["verify"] is expected_onnx_verify
        assert run_engine.called is verify

    @pytest.mark.requires(TORCH_DIM_HINTS_AVAILABLE)
    def test_export_tensorrt__verify_raises_on_different_outputs(
        self, tmp_path: Path, mocker: MockerFixture
    ) -> None:
        mocker.patch(
            "lightly_train._export.export_tensorrt.tensorrt_helpers.export_tensorrt"
        )
        mocker.patch(
            "lightly_train._export.export_tensorrt.tensorrt_helpers.run_tensorrt_engine",
            return_value={"scores": torch.full((1,), 100.0)},
        )

        with pytest.raises(AssertionError):
            _Model().export_tensorrt(tmp_path / "model.engine")

    @pytest.mark.requires(TORCH_DIM_HINTS_AVAILABLE)
    @pytest.mark.parametrize(
        ("onnx_args", "expected_batch_size"),
        [
            (None, 4),
            ({"dynamic_batch_size": False}, 1),
            ({"dynamic_batch_size": False, "batch_size": 3}, 3),
        ],
    )
    def test_export_tensorrt__verify_batch_size(
        self,
        tmp_path: Path,
        mocker: MockerFixture,
        onnx_args: dict[str, Any] | None,
        expected_batch_size: int,
    ) -> None:
        mocker.patch(
            "lightly_train._export.export_tensorrt.tensorrt_helpers.export_tensorrt"
        )
        run_engine = mocker.patch(
            "lightly_train._export.export_tensorrt.tensorrt_helpers.run_tensorrt_engine",
            side_effect=_run_model,
        )

        _Model().export_tensorrt(
            tmp_path / "model.engine",
            onnx_args=onnx_args,
            max_batchsize=8,
            opt_batchsize=4,
        )

        images = run_engine.call_args.kwargs["inputs"]["images"]
        assert images.shape == (expected_batch_size, 3, 8, 8)


def _run_model(*, engine_path: Path, inputs: dict[str, Tensor]) -> dict[str, Tensor]:
    return {"scores": _Model()(**inputs).scores.detach()}
