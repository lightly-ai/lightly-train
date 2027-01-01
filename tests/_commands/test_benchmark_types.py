#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

import pytest
import torch
from pydantic import ValidationError

from lightly_train._commands.benchmark_types import (
    ExportPrecision,
    ONNXBackendArgs,
    ONNXProvider,
    OpenVINOBackendArgs,
    TensorRTBackendArgs,
    TorchBackendArgs,
    TorchPrecision,
)


class TestTorchPrecision:
    @pytest.mark.parametrize(
        "precision, dtype, autocast_dtype",
        [
            (TorchPrecision.F32_TRUE, torch.float32, None),
            (TorchPrecision.F16_TRUE, torch.float16, None),
            (TorchPrecision.BF16_TRUE, torch.bfloat16, None),
            (TorchPrecision.F16_MIXED, torch.float32, torch.float16),
            (TorchPrecision.BF16_MIXED, torch.float32, torch.bfloat16),
        ],
    )
    def test_dtypes(
        self,
        precision: TorchPrecision,
        dtype: torch.dtype,
        autocast_dtype: torch.dtype | None,
    ) -> None:
        assert precision.dtype() == dtype
        assert precision.autocast_dtype() == autocast_dtype


class TestExportPrecision:
    @pytest.mark.parametrize(
        "precision, dtype, export_precision",
        [
            (ExportPrecision.F32_TRUE, torch.float32, "fp32"),
            (ExportPrecision.F16_TRUE, torch.float16, "fp16"),
            (ExportPrecision.INT8, torch.float32, "int8"),
        ],
    )
    def test_dtypes(
        self, precision: ExportPrecision, dtype: torch.dtype, export_precision: str
    ) -> None:
        assert precision.dtype() == dtype
        assert precision.export_precision() == export_precision


class TestONNXProvider:
    @pytest.mark.parametrize(
        "provider, first, uses_cuda",
        [
            (ONNXProvider.CPU, "CPUExecutionProvider", False),
            (ONNXProvider.CUDA, "CUDAExecutionProvider", True),
            (ONNXProvider.TENSORRT, "TensorrtExecutionProvider", True),
        ],
    )
    def test_execution_providers(
        self, provider: ONNXProvider, first: str, uses_cuda: bool
    ) -> None:
        providers = provider.execution_providers()
        assert providers[0] == first
        assert providers[-1] == "CPUExecutionProvider"
        assert provider.uses_cuda() == uses_cuda


def test_backend_args__string_values() -> None:
    torch_args = TorchBackendArgs.model_validate({"precision": "bf16-mixed"})
    onnx_args = ONNXBackendArgs.model_validate(
        {"provider": "tensorrt", "precision": "16-true"}
    )
    tensorrt_args = TensorRTBackendArgs.model_validate({"precision": "16-true"})

    assert torch_args.precision == TorchPrecision.BF16_MIXED
    assert onnx_args.provider == ONNXProvider.TENSORRT
    assert onnx_args.precision == ExportPrecision.F16_TRUE
    assert tensorrt_args.precision == ExportPrecision.F16_TRUE


def test_backend_args__old_precision_name() -> None:
    with pytest.raises(ValidationError):
        TorchBackendArgs.model_validate({"precision": "fp16-mixed"})


def test_backend_args__int8() -> None:
    args = OpenVINOBackendArgs.model_validate({"precision": "int8"})
    assert args.precision == ExportPrecision.INT8


@pytest.mark.parametrize("backend_args_cls", [ONNXBackendArgs, TensorRTBackendArgs])
def test_backend_args__int8_not_supported(
    backend_args_cls: type[ONNXBackendArgs] | type[TensorRTBackendArgs],
) -> None:
    with pytest.raises(ValidationError, match="only supported by the OpenVINO backend"):
        backend_args_cls.model_validate({"precision": "int8"})
