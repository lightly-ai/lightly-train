#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

import copy
import logging
from dataclasses import dataclass, fields
from typing import Any, Callable, Literal

import torch
from torch import Tensor
from torch.nn import Module

from lightly_train import _logging
from lightly_train._commands import _warnings
from lightly_train._export import onnx_quantization
from lightly_train._export.export import DynamoExportMixin
from lightly_train._export.onnx_helpers import (
    check_onnx_dynamo_requirements,
    fix_topological_order,
    prepare_for_onnx_export,
    remove_duplicate_cast_nodes,
    remove_redundant_casts,
    repair_value_info,
    write_onnx_metadata,
)
from lightly_train.types import PathLike

logger = logging.getLogger(__name__)

# The dynamo exporter implements its operators with opset 18 and cannot reliably target
# older versions.
MIN_ONNX_OPSET_VERSION = 18


@dataclass(frozen=True)
class ONNXExportPrecisionPolicy:
    """Task-specific operators that must stay in FP32 in FP16 ONNX exports."""

    fp32_onnx_op_types: tuple[str, ...] = ()


class ONNXExportMixin(DynamoExportMixin):
    """Common ONNX export pipeline for TaskModels with typed I/O."""

    @property
    def onnx_export_precision_policy(self) -> ONNXExportPrecisionPolicy:
        return ONNXExportPrecisionPolicy()

    @torch.no_grad()
    def export_onnx(
        self,
        out: PathLike,
        *,
        precision: Literal["fp32", "fp16"] = "fp32",
        batch_size: int = 1,
        dynamic_batch_size: bool = True,
        opset_version: int | None = None,
        simplify: bool = True,
        verify: bool = True,
        format_args: dict[str, Any] | None = None,
        shape_overrides: dict[str, tuple[int | None, ...]] | None = None,
    ) -> None:
        """Export the model to ONNX from its ``ModelInputSpec``.

        ``opset_version`` must be at least 18. If None, PyTorch's default opset is used.
        """
        self._export_onnx(
            out=out,
            precision=precision,
            batch_size=batch_size,
            dynamic_batch_size=dynamic_batch_size,
            opset_version=opset_version,
            simplify=simplify,
            verify=verify,
            format_args=format_args,
            shape_overrides=shape_overrides,
        )

    def _export_onnx(
        self,
        *,
        out: PathLike,
        precision: Literal["fp32", "fp16"] = "fp32",
        batch_size: int = 1,
        dynamic_batch_size: bool = True,
        opset_version: int | None = None,
        simplify: bool = True,
        verify: bool = True,
        format_args: dict[str, Any] | None = None,
        shape_overrides: dict[str, tuple[int | None, ...]] | None = None,
        quantize: Callable[[PathLike, dict[str, list[str]]], None] | None = None,
        int8_verify_inputs: dict[str, Tensor] | None = None,
    ) -> None:
        """Export the model to ONNX.

        ``quantize`` receives the path of the ONNX model and the module names of each
        node, and quantizes the model in place. ``int8_verify_inputs`` are the inputs used
        to verify the quantized model.
        """
        _warnings.filter_export_warnings()
        _logging.set_up_console_logging()
        if precision not in ("fp32", "fp16"):
            raise ValueError(
                f"Invalid precision '{precision}'. Must be one of 'fp32', 'fp16'."
            )
        if precision == "fp16" and not simplify:
            raise ValueError("fp16 precision requires simplify=True.")
        if opset_version is not None and opset_version < MIN_ONNX_OPSET_VERSION:
            raise ValueError(
                f"Unsupported opset_version {opset_version}. ONNX export for this model "
                f"requires opset_version>={MIN_ONNX_OPSET_VERSION}."
            )

        check_onnx_dynamo_requirements()
        # torch.export cannot trace all operators on MPS.
        exporter = copy.deepcopy(self) if _is_on_mps(self) else self
        module = exporter._prepare_for_export()
        if exporter is not self:
            module.cpu()
        prepare_for_onnx_export(module)

        program = exporter.export(
            batch_size=batch_size,
            dynamic_batch_size=dynamic_batch_size,
            shape_overrides=shape_overrides,
        )
        first_parameter = next(module.parameters(), None)
        device = (
            first_parameter.device
            if first_parameter is not None
            else torch.device("cpu")
        )
        example_inputs = exporter.model_input_spec.example_inputs(
            batch_size=2 if dynamic_batch_size else batch_size,
            device=device,
            dtype=torch.float32,
            shape_overrides=shape_overrides,
        )
        dynamic_shapes = exporter.model_input_spec.dynamic_shapes(
            dynamic_batch_size=dynamic_batch_size
        )
        example_output = module(**example_inputs)
        output_names = [field.name for field in fields(example_output)]

        logger.info(f"Exporting ONNX model to '{out}'")
        torch.onnx.export(
            program,
            f=str(out),
            input_names=list(exporter.model_input_spec.input_specs),
            output_names=output_names,
            opset_version=opset_version,
            dynamo=True,
            report=False,
            optimize=True,
            verify=verify,
            dynamic_shapes=dynamic_shapes,
            **(format_args or {}),
        )
        exporter._apply_onnx_export_graph_precision(out=out, precision=precision)

        node_modules = {}
        if quantize is not None:
            import onnx

            node_modules = onnx_quantization.get_node_modules(
                model=onnx.load(str(out)), program=program
            )

        if simplify:
            import onnxslim  # type: ignore[import-not-found,import-untyped]

            onnxslim.slim(
                str(out), output_model=out, skip_optimizations=["constant_folding"]
            )
        # Repair stale/incorrect intermediate shape annotations left by the dynamo
        # exporter so that verify (onnx.checker full_check) and downstream consumers
        # such as TensorRT get a consistent graph.
        repair_value_info(out=out)
        if quantize is not None:
            quantize(out, node_modules)
        write_onnx_metadata(out=out, metadata=exporter.export_metadata())

        if verify:
            exporter._verify_onnx_export(
                out=out,
                example_inputs=(
                    example_inputs if int8_verify_inputs is None else int8_verify_inputs
                ),
                precision=precision,
                quantized=quantize is not None,
            )
        logger.info(f"Successfully exported ONNX model to '{out}'")

    def _apply_onnx_export_graph_precision(
        self, *, out: PathLike, precision: Literal["fp32", "fp16"]
    ) -> None:
        if precision != "fp16":
            return
        import onnx
        from onnxruntime.transformers import float16 as ort_float16

        model = onnx.load(str(out))
        op_block_list = list(ort_float16.DEFAULT_OP_BLOCK_LIST) + list(
            self.onnx_export_precision_policy.fp32_onnx_op_types
        )
        model = ort_float16.convert_float_to_float16(model, op_block_list=op_block_list)
        remove_duplicate_cast_nodes(model)
        remove_redundant_casts(model)
        fix_topological_order(model)
        onnx.save(model, str(out))

    def _verify_onnx_export(
        self,
        *,
        out: PathLike,
        example_inputs: dict[str, Tensor],
        precision: Literal["fp32", "fp16"],
        quantized: bool = False,
    ) -> None:
        logger.info("Verifying ONNX model")
        import onnx
        import onnxruntime as ort

        onnx.checker.check_model(str(out), full_check=True)
        if (
            precision == "fp16"
            and "CUDAExecutionProvider" not in ort.get_available_providers()
        ):
            logger.warning(
                "Skipping ONNX runtime verification for fp16 model because "
                "CUDAExecutionProvider is not available in onnxruntime."
            )
            return

        session = ort.InferenceSession(str(out))
        session_input_types = {
            input_.name: input_.type for input_ in session.get_inputs()
        }

        def run_onnx(inputs: dict[str, Tensor]) -> list[Tensor]:
            input_feed = {}
            for name, tensor in inputs.items():
                if (
                    tensor.is_floating_point()
                    and session_input_types.get(name) == "tensor(float16)"
                ):
                    tensor = tensor.half()
                input_feed[name] = tensor.numpy()
            return [torch.from_numpy(value) for value in session.run(None, input_feed)]

        self._verify_export(
            example_inputs=example_inputs, run_exported=run_onnx, warn_only=quantized
        )


def _is_on_mps(module: object) -> bool:
    if not isinstance(module, Module):
        return False
    parameter = next(module.parameters(), None)
    return parameter is not None and parameter.device.type == "mps"
