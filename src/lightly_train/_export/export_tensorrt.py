#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

import logging
from abc import abstractmethod
from dataclasses import dataclass, fields
from typing import Any, Literal

import torch
from torch import Tensor

from lightly_train._export import tensorrt_helpers
from lightly_train._export.export_onnx import ONNXExportMixin
from lightly_train._task_models.task_model import TaskModel
from lightly_train.types import PathLike

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TensorRTExportPolicy:
    """Task-specific TensorRT engine build settings."""

    strongly_typed: bool
    fp32_attention_scores: bool


class TensorRTExportMixin(ONNXExportMixin):
    """Build TensorRT engines from the ONNX export."""

    @abstractmethod
    def tensorrt_export_policy(
        self, precision: Literal["fp32", "fp16"]
    ) -> TensorRTExportPolicy: ...

    @torch.no_grad()
    def export_tensorrt(
        self,
        out: PathLike,
        *,
        precision: Literal["fp32", "fp16"] = "fp32",
        onnx_args: dict[str, Any] | None = None,
        max_batchsize: int = 1,
        opt_batchsize: int = 1,
        min_batchsize: int = 1,
        verbose: bool = False,
        verify: bool = True,
    ) -> None:
        """Build a TensorRT engine from an ONNX model.

        .. note::
            TensorRT is not part of LightlyTrain’s dependencies and must be installed separately.
            Installation depends on your OS, Python version, GPU, and NVIDIA driver/CUDA setup.
            See the [TensorRT documentation](https://docs.nvidia.com/deeplearning/tensorrt/latest/installing-tensorrt/installing.html) for more details.
            TensorRT 11 is not supported yet. On CUDA 12.x systems you can often install
            the Python package via `pip install "tensorrt-cu12<11"`.

        This loads the ONNX file, parses it with TensorRT, infers the static input
        shape (C, H, W) from the `"images"` input, and creates an engine with a
        dynamic batch dimension in the range `[min_batchsize, opt_batchsize, max_batchsize]`.
        Spatial dimensions must be static in the ONNX model (dynamic H/W are not yet supported).

        The engine is serialized and written to `out`.

        Args:
            out:
                Path where the TensorRT engine will be saved.
            precision:
                Precision for ONNX export and TensorRT engine building. Either
                "fp32" or "fp16".
            onnx_args:
                Optional arguments to pass to `export_onnx` when exporting
                the ONNX model prior to building the TensorRT engine. If None,
                default arguments are used and the ONNX file is saved alongside
                the TensorRT engine with the same name but `.onnx` extension.
            max_batchsize:
                Maximum supported batch size.
            opt_batchsize:
                Batch size TensorRT optimizes for.
            min_batchsize:
                Minimum supported batch size.
            verbose:
                Enable verbose TensorRT logging.
            verify:
                If True, compare the outputs of the ONNX model and of the TensorRT
                engine to the PyTorch model. Set `verify` in `onnx_args` to control
                the ONNX check separately.

        Raises:
            AssertionError: If the verification fails.
            FileNotFoundError: If the ONNX file does not exist.
            RuntimeError: If the ONNX cannot be parsed, engine building fails, or TensorRT>=11 is installed.
            ValueError: If batch size constraints are invalid or H/W are dynamic.
        """
        if not isinstance(self, TaskModel):
            raise TypeError(
                "TensorRTExportMixin can only be used with TaskModel subclasses."
            )
        model_dtype = next(self.parameters()).dtype

        onnx_args = dict(onnx_args) if onnx_args is not None else {}
        onnx_args.setdefault("precision", precision)
        onnx_args.setdefault("verify", verify)

        policy = self.tensorrt_export_policy(precision)
        if policy.strongly_typed:
            logger.info("Using a strongly-typed TensorRT network.")

        tensorrt_helpers.export_tensorrt(
            export_onnx_fn=self.export_onnx,
            out=out,
            precision=precision,
            model_dtype=model_dtype,
            onnx_args=onnx_args,
            max_batchsize=max_batchsize,
            opt_batchsize=opt_batchsize,
            min_batchsize=min_batchsize,
            fp32_attention_scores=policy.fp32_attention_scores,
            strongly_typed=policy.strongly_typed,
            verbose=verbose,
        )

        if verify:
            # A static ONNX batch size fixes the batch size of the engine.
            dynamic_batch_size = onnx_args.get("dynamic_batch_size", True)
            # Batch size 1 would not detect outputs that are only wrong for batches.
            dynamic_verify_batch_size = min(max_batchsize, max(min_batchsize, 2))
            self._verify_tensorrt_export(
                out=out,
                batch_size=(
                    dynamic_verify_batch_size
                    if dynamic_batch_size
                    else onnx_args.get("batch_size", 1)
                ),
                shape_overrides=onnx_args.get("shape_overrides"),
            )

    def _verify_tensorrt_export(
        self,
        *,
        out: PathLike,
        batch_size: int,
        shape_overrides: dict[str, tuple[int | None, ...]] | None,
    ) -> None:
        if not isinstance(self, TaskModel):
            raise TypeError(
                "TensorRTExportMixin can only be used with TaskModel subclasses."
            )
        logger.info("Verifying TensorRT engine")
        device = next(self.parameters()).device
        # The output names do not depend on the batch size.
        output = self(
            **self.model_input_spec.example_inputs(
                batch_size=1,
                device=device,
                dtype=torch.float32,
                shape_overrides=shape_overrides,
            )
        )
        output_names = [field.name for field in fields(output)]
        example_inputs = self.model_input_spec.example_inputs(
            batch_size=batch_size,
            device=device,
            dtype=torch.float32,
            shape_overrides=shape_overrides,
        )

        def run_tensorrt(inputs: dict[str, Tensor]) -> list[Tensor]:
            outputs = tensorrt_helpers.run_tensorrt_engine(
                engine_path=out, inputs=inputs
            )
            return [outputs[name] for name in output_names]

        self._verify_export(example_inputs=example_inputs, run_exported=run_tensorrt)
