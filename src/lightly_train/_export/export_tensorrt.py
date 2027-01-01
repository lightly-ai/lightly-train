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
from collections.abc import Sequence
from dataclasses import dataclass, fields
from functools import partial
from typing import Any, Callable, Literal

import torch
from numpy.typing import NDArray
from torch import Tensor

from lightly_train._export import calibration, onnx_quantization, tensorrt_helpers
from lightly_train._export.export_onnx import ONNXExportMixin
from lightly_train._task_models.task_model import TaskModel
from lightly_train.types import PathLike

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TensorRTExportPolicy:
    """Task-specific TensorRT engine build settings."""

    strongly_typed: bool
    fp32_attention_scores: bool


@dataclass(frozen=True)
class TensorRTInt8Policy:
    """Task-specific settings for int8 TensorRT engines."""

    # Names of modules that stay in floating point. Supports "*", e.g. "decoder.*_head".
    float_modules: tuple[str, ...] = ()
    # Apply SmoothQuant. Reduces the accuracy loss of ViTs.
    smooth_quant: bool = False
    # False if int8 is known to reduce the accuracy a lot.
    accurate: bool = True


class TensorRTExportMixin(ONNXExportMixin, calibration.CalibrationMixin):
    """Build TensorRT engines from the ONNX export."""

    @abstractmethod
    def tensorrt_export_policy(
        self, precision: Literal["fp32", "fp16"]
    ) -> TensorRTExportPolicy: ...

    @abstractmethod
    def tensorrt_int8_policy(self) -> TensorRTInt8Policy: ...

    @torch.no_grad()
    def export_tensorrt(
        self,
        out: PathLike,
        *,
        precision: Literal["fp32", "fp16", "int8"] = "fp32",
        calibration_data: PathLike | Sequence[PathLike] | None = None,
        float_modules: Sequence[str] | None = None,
        smooth_quant: bool | None = None,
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
                "fp32", "fp16", or "int8".

                "int8" quantizes the model and requires `calibration_data`. Modules
                that are sensitive to quantization stay in floating point and run in
                fp16 if the GPU supports it. "int8" is not always faster than "fp16".
            calibration_data:
                Path or list of paths to images and directories with images.
                Directories are searched recursively. Up to 300 images are used. Use
                images that are representative for inference, for example training
                images. Labels are not needed. Only supported for "int8".
            float_modules:
                Names of modules that stay in floating point, for example
                `["decoder", "backbone.*.blocks.0"]`. `*` matches any characters. If
                None, the defaults of the model are used. Pass an empty list to quantize
                all modules. Only supported for "int8".
            smooth_quant:
                If True, apply SmoothQuant before the quantization. It can improve the
                accuracy of models with transformer backbones. If None, the default of
                the model is used. Only supported for "int8".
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
                the ONNX check separately. For "int8" the outputs are compared on
                calibration images, and large differences only log a warning.

        Raises:
            AssertionError: If the verification fails.
            FileNotFoundError: If the ONNX file does not exist.
            RuntimeError: If the ONNX cannot be parsed, engine building fails, or TensorRT>=11 is installed.
            ValueError: If batch size constraints are invalid, H/W are dynamic, `calibration_data`, `float_modules`, or `smooth_quant` do not match `precision`, or a name in `float_modules` does not match any module.
        """
        if not isinstance(self, TaskModel):
            raise TypeError(
                "TensorRTExportMixin can only be used with TaskModel subclasses."
            )
        model_dtype = next(self.parameters()).dtype

        onnx_args = dict(onnx_args) if onnx_args is not None else {}
        onnx_args.setdefault("verify", verify)
        export_onnx_fn: Callable[..., None] = self.export_onnx
        # A static ONNX batch size fixes the batch size of the engine.
        static_batch_size = (
            None
            if onnx_args.get("dynamic_batch_size", True)
            else onnx_args.get("batch_size", 1)
        )
        calibration_images = None
        if precision == "int8":
            if calibration_data is None:
                raise ValueError("precision 'int8' requires calibration_data.")
            if onnx_args.setdefault("precision", "fp32") != "fp32":
                raise ValueError(
                    "precision 'int8' requires an fp32 ONNX model, got precision "
                    f"'{onnx_args['precision']}' in onnx_args."
                )
            calibration_images = calibration.list_calibration_images(calibration_data)
            export_onnx_fn = partial(
                self._export_onnx,
                quantize=self._get_quantize_fn(
                    images=calibration_images,
                    float_modules=float_modules,
                    smooth_quant=smooth_quant,
                    batch_size=static_batch_size or 1,
                ),
                int8_verify_inputs=self._get_calibration_batch(
                    images=calibration_images,
                    batch_size=static_batch_size
                    or min(len(calibration_images), calibration.MAX_VERIFY_IMAGES),
                ),
            )
            fp16_policy = self.tensorrt_export_policy("fp16")
            # Strongly typed int8 engines return wrong outputs for some models with
            # TensorRT 10.16. Models that need a strongly typed fp16 engine overflow in
            # fp16 attention, so their attention scores are forced to fp32 instead.
            policy = TensorRTExportPolicy(
                strongly_typed=False,
                fp32_attention_scores=(
                    fp16_policy.fp32_attention_scores or fp16_policy.strongly_typed
                ),
            )
        else:
            for name, value in (
                ("calibration_data", calibration_data),
                ("float_modules", float_modules),
                ("smooth_quant", smooth_quant),
            ):
                if value is not None:
                    raise ValueError(
                        f"{name} is only supported for precision 'int8', got precision "
                        f"'{precision}'."
                    )
            onnx_args.setdefault("precision", precision)
            policy = self.tensorrt_export_policy(precision)
        if policy.strongly_typed:
            logger.info("Using a strongly-typed TensorRT network.")

        tensorrt_helpers.export_tensorrt(
            export_onnx_fn=export_onnx_fn,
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
            self._verify_tensorrt_export(
                out=out,
                batch_size=static_batch_size or opt_batchsize,
                shape_overrides=onnx_args.get("shape_overrides"),
                calibration_images=calibration_images,
            )

    def _get_quantize_fn(
        self,
        *,
        images: Sequence[PathLike],
        float_modules: Sequence[str] | None,
        smooth_quant: bool | None,
        batch_size: int,
    ) -> Callable[[PathLike, dict[str, list[str]]], None]:
        policy = self.tensorrt_int8_policy()
        if not policy.accurate:
            logger.warning(
                "Precision 'int8' can reduce the accuracy of this model a lot. Measure "
                "the accuracy of the exported model before using it."
            )

        def get_inputs(image: PathLike) -> dict[str, NDArray[Any]]:
            # Models with a static batch size only accept full batches.
            return {
                name: tensor.repeat(batch_size, *[1] * (tensor.ndim - 1)).numpy()
                for name, tensor in self.preprocess_calibration_image(image).items()
            }

        def quantize(path: PathLike, node_modules: dict[str, list[str]]) -> None:
            logger.info(f"Calibrating with {len(images)} images")
            onnx_quantization.quantize_onnx(
                path=path,
                images=images,
                get_inputs=get_inputs,
                node_modules=node_modules,
                float_modules=(
                    policy.float_modules if float_modules is None else float_modules
                ),
                smooth_quant=(
                    policy.smooth_quant if smooth_quant is None else smooth_quant
                ),
            )

        return quantize

    def _verify_tensorrt_export(
        self,
        *,
        out: PathLike,
        batch_size: int,
        shape_overrides: dict[str, tuple[int | None, ...]] | None,
        calibration_images: Sequence[PathLike] | None,
    ) -> None:
        if not isinstance(self, TaskModel):
            raise TypeError(
                "TensorRTExportMixin can only be used with TaskModel subclasses."
            )
        logger.info("Verifying TensorRT engine")
        example_inputs = self.model_input_spec.example_inputs(
            batch_size=batch_size,
            device=next(self.parameters()).device,
            dtype=torch.float32,
            shape_overrides=shape_overrides,
        )
        output_names = [field.name for field in fields(self(**example_inputs))]
        if calibration_images is not None:
            example_inputs = self._get_calibration_batch(
                images=calibration_images, batch_size=batch_size
            )

        def run_tensorrt(inputs: dict[str, Tensor]) -> list[Tensor]:
            outputs = tensorrt_helpers.run_tensorrt_engine(
                engine_path=out, inputs=inputs
            )
            return [outputs[name] for name in output_names]

        self._verify_export(
            example_inputs=example_inputs,
            run_exported=run_tensorrt,
            warn_only=calibration_images is not None,
        )
