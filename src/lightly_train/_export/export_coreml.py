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
import sys
from collections.abc import Iterable, Sequence
from dataclasses import fields
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from unittest import mock

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from lightly_train import _logging
from lightly_train._commands import _warnings
from lightly_train._export import calibration
from lightly_train._export.export import DynamoExportMixin, get_node_modules
from lightly_train.types import PathLike

if TYPE_CHECKING:
    import coremltools as ct

logger = logging.getLogger(__name__)

# Additions and pooling layers stay in fp16. LT-DETR mAP drops to 0 with quantized
# additions, and PicoDet mAP with quantized pooling layers.
_QUANTIZED_OPS = ("conv", "linear")
# Activation functions that are fused with a preceding quantized operation.
_FUSED_OPS = (
    "hard_sigmoid",
    "leaky_relu",
    "relu",
    "relu6",
    "scaled_tanh",
    "sigmoid",
    "tanh",
)


class CoreMLExportMixin(DynamoExportMixin, calibration.CalibrationMixin):
    """Export task models with typed I/O to Core ML."""

    @torch.no_grad()
    def export_coreml(
        self,
        out: PathLike,
        *,
        precision: Literal["fp32", "fp16", "int8"] = "fp16",
        calibration_data: PathLike | Sequence[PathLike] | None = None,
        float_modules: Sequence[str] | None = None,
        batch_size: int = 1,
        verify: bool = True,
    ) -> None:
        """Export the model to Core ML.

        The exported model requires iOS 17, macOS 14, or newer. It has a fixed batch
        size and returns the raw model outputs. Pre- and postprocessing are not part of
        it. Class names and image normalization are stored in the user-defined metadata.

        Requires ``pip install "lightly-train[coreml]"``.

        Args:
            out:
                Path where the model will be saved. Must end in ``.mlpackage``.
            precision:
                Precision of the exported model. Either "fp32", "fp16", or "int8".

                The Neural Engine only runs "fp16" and "int8" models.

                "int8" quantizes convolutions and linear layers. All other operations
                run in fp16. Requires ``calibration_data`` and macOS.
            calibration_data:
                Path or list of paths to images and directories with images.
                Directories are searched recursively. Up to 300 images are used. Use
                images that are representative for inference, for example training
                images. Labels are not needed. Only supported for "int8".
            float_modules:
                Names of modules that stay in floating point, for example
                ``["decoder", "backbone.*.blocks.0"]``. ``*`` matches any characters.
                Only supported for "int8".
            batch_size:
                Batch size of the model input.
            verify:
                If True, run the exported model on CPU and compare its outputs to the
                PyTorch model. For "int8" the outputs are compared on calibration
                images. Large differences only log a warning for "fp16" and "int8".
                Skipped on other platforms than macOS.

        Raises:
            ImportError:
                If coremltools is not installed.
            RuntimeError:
                If ``precision`` is "int8" and the platform is not macOS.
            ValueError:
                If ``precision`` is invalid, ``out`` does not end in ``.mlpackage``,
                ``calibration_data`` or ``float_modules`` do not match ``precision``, or
                a name in ``float_modules`` does not match any module.
        """
        _warnings.filter_export_warnings()
        _logging.set_up_console_logging()
        calibration.check_int8_args(
            precision=precision,
            calibration_data=calibration_data,
            float_modules=float_modules,
        )
        out = Path(out)
        if out.suffix != ".mlpackage":
            raise ValueError(
                f"Core ML output path must end in '.mlpackage', got '{out}'."
            )
        try:
            import coremltools as ct
        except ImportError as error:
            raise ImportError(
                "coremltools is not installed. Install it with "
                '`pip install "lightly-train[coreml]"`.'
            ) from error
        is_macos = sys.platform == "darwin"
        if precision == "int8" and not is_macos:
            raise RuntimeError("Core ML export with precision 'int8' requires macOS.")
        calibration_images = (
            None
            if calibration_data is None
            else calibration.list_calibration_images(calibration_data)
        )

        exporter = copy.deepcopy(self)
        module = exporter._prepare_for_export().cpu()
        example_inputs = self.model_input_spec.example_inputs(
            batch_size=batch_size, device=torch.device("cpu"), dtype=torch.float32
        )
        output_names = [field.name for field in fields(module(**example_inputs))]
        program = exporter.export(
            batch_size=batch_size, dynamic_batch_size=False
        ).run_decompositions({})

        logger.info(f"Exporting Core ML model to '{out}'")
        model = ct.convert(
            program,
            inputs=[
                ct.TensorType(name=name, shape=tuple(tensor.shape), dtype=np.float32)
                for name, tensor in example_inputs.items()
            ],
            outputs=[
                ct.TensorType(name=name, dtype=np.float32) for name in output_names
            ],
            compute_precision=(
                ct.precision.FLOAT32 if precision == "fp32" else ct.precision.FLOAT16
            ),
            minimum_deployment_target=ct.target.iOS17,
            compute_units=ct.ComputeUnit.CPU_ONLY,
            skip_model_load=True,
        )
        if calibration_images is not None:
            logger.info(f"Calibrating with {len(calibration_images)} images")
            model = _quantize(
                model=model,
                # Models have a static batch size and only accept full batches.
                inputs=(
                    {
                        name: tensor.numpy()
                        for name, tensor in self._get_calibration_batch(
                            images=[image], batch_size=batch_size
                        ).items()
                    }
                    for image in calibration_images
                ),
                float_modules=() if float_modules is None else float_modules,
                node_modules=get_node_modules(program),
            )
        for key, value in self.export_metadata().items():
            model.user_defined_metadata[key] = value
        model.save(str(out))

        if verify and not is_macos:
            logger.warning("Skipping verification. Core ML models only run on macOS.")
        elif verify:
            logger.info("Verifying Core ML model")
            loaded_model = ct.models.MLModel(
                str(out), compute_units=ct.ComputeUnit.CPU_ONLY
            )

            def run_coreml(inputs: dict[str, Tensor]) -> list[Tensor]:
                outputs = loaded_model.predict(
                    {name: tensor.numpy() for name, tensor in inputs.items()}
                )
                return [torch.from_numpy(outputs[name]) for name in output_names]

            self._verify_export(
                example_inputs=(
                    example_inputs
                    if calibration_images is None
                    else self._get_calibration_batch(
                        images=calibration_images, batch_size=batch_size
                    )
                ),
                run_exported=run_coreml,
                warn_only=precision != "fp32",
            )
        logger.info(f"Successfully exported Core ML model to '{out}'")


def _quantize(
    *,
    model: ct.models.MLModel,
    inputs: Iterable[dict[str, NDArray[Any]]],
    float_modules: Sequence[str],
    node_modules: dict[str, list[str]],
) -> ct.models.MLModel:
    """Quantize activations and weights to int8."""
    from coremltools.optimize import coreml as cto
    from coremltools.optimize.coreml import _post_training_quantization

    block = _get_block(model.get_spec())
    op_modules = {
        operation.outputs[0].name: _get_op_modules(
            name=operation.outputs[0].name, node_modules=node_modules
        )
        for operation in block.operations
        if operation.outputs and operation.type != "const"
    }
    float_ops = set(
        calibration.match_module_ops(op_modules=op_modules, module_names=float_modules)
    )
    activation_ranges = _get_activation_ranges(model=model, inputs=inputs)
    float_ops.update(
        _get_ops_without_range(block=block, activation_ranges=activation_ranges)
    )
    activation_config = cto.OptimizationConfig(
        op_type_configs={
            # Symmetric activations reduce the mAP by 3 to 10 points.
            name: cto.OpLinearQuantizerConfig(mode="linear")
            for name in _QUANTIZED_OPS
        },
        # None disables the quantization of an operation.
        op_name_configs={name: None for name in float_ops},
    )
    # Select the weights by name. Coremltools raises an error for weights that are
    # shared with other operations if the operations are selected instead.
    weight_config = cto.OptimizationConfig(
        op_name_configs={
            name: cto.OpLinearQuantizerConfig(mode="linear_symmetric")
            for name in _get_weight_names(block=block, float_ops=float_ops)
        }
    )

    # Replace the calibration of coremltools. Version 9.0 only uses the activation
    # ranges of the last image, which is fixed in
    # https://github.com/apple/coremltools/pull/2724. It also compiles the model for
    # every image, which takes more than 10 seconds per image for LT-DETR.
    with mock.patch.object(
        _post_training_quantization,
        "_get_activation_calibration_stats",
        return_value={
            name: {"rmin": minimum, "rmax": maximum}
            for name, (minimum, maximum) in activation_ranges.items()
        },
    ):
        model = _post_training_quantization.linear_quantize_activations(
            model, activation_config, sample_data=[]
        )
    return cto.linear_quantize_weights(model, weight_config)


def _get_weight_names(*, block: Any, float_ops: set[str]) -> list[str]:
    """Return the constants that are only used by quantized operations."""
    quantized: set[str] = set()
    other: set[str] = set()
    for operation in block.operations:
        if operation.type == "const":
            continue
        is_quantized = (
            operation.type in _QUANTIZED_OPS
            and operation.outputs[0].name not in float_ops
        )
        (quantized if is_quantized else other).update(_get_tensor_names(operation))
    return [
        operation.outputs[0].name
        for operation in block.operations
        if operation.type == "const"
        and operation.outputs[0].name in quantized
        and operation.outputs[0].name not in other
    ]


def _get_activation_ranges(
    *, model: ct.models.MLModel, inputs: Iterable[dict[str, NDArray[Any]]]
) -> dict[str, tuple[float, float]]:
    """Return the minimum and maximum of all tensors needed for quantization."""
    import coremltools as ct

    # Add the tensors to the model outputs. Only add the required ones because Core ML
    # crashes for some models if all tensors are outputs.
    spec = model.get_spec()
    block = _get_block(spec)
    required = {
        name
        for operation in block.operations
        if operation.type in (*_QUANTIZED_OPS, *_FUSED_OPS, "concat")
        for name in _get_tensor_names(operation)
    } - set(block.outputs)
    data_types = ct.proto.MIL_pb2.DataType
    array_types = ct.proto.FeatureTypes_pb2.ArrayFeatureType
    feature_types = {
        data_types.FLOAT16: array_types.FLOAT16,
        data_types.FLOAT32: array_types.FLOAT32,
    }
    for operation in block.operations:
        if operation.type == "const":
            continue
        for output in operation.outputs:
            data_type = output.type.tensorType.dataType
            if output.name not in required or data_type not in feature_types:
                continue
            block.outputs.append(output.name)
            description = spec.description.output.add()
            description.name = output.name
            description.type.multiArrayType.dataType = feature_types[data_type]
    calibration_model = ct.models.MLModel(
        spec, weights_dir=model.weights_dir, compute_units=ct.ComputeUnit.CPU_ONLY
    )

    ranges: dict[str, tuple[float, float]] = {}
    for model_inputs in inputs:
        tensors = {**model_inputs, **calibration_model.predict(model_inputs)}
        for name, tensor in tensors.items():
            minimum, maximum = ranges.get(name, (np.inf, -np.inf))
            ranges[name] = (
                min(minimum, float(np.min(tensor))),
                max(maximum, float(np.max(tensor))),
            )
    ranges = {
        name: range_ for name, range_ in ranges.items() if _is_quantizable(range_)
    }

    # The inputs and outputs of concat operations must have the same range.
    concats = [
        [name for name in _get_tensor_names(operation) if name in ranges]
        for operation in block.operations
        if operation.type == "concat"
    ]
    changed = True
    while changed:
        changed = False
        for names in concats:
            if len({ranges[name] for name in names}) > 1:
                minimum = min(ranges[name][0] for name in names)
                maximum = max(ranges[name][1] for name in names)
                ranges.update({name: (minimum, maximum) for name in names})
                changed = True
    return ranges


def _is_quantizable(range_: tuple[float, float]) -> bool:
    """Check if the int8 scale of the range is a normal fp16 number."""
    # Int8 ranges always include zero.
    size = max(range_[1], 0.0) - min(range_[0], 0.0)
    fp16 = np.finfo(np.float16)
    return bool(255 * fp16.tiny <= size <= fp16.max)


def _get_ops_without_range(
    *, block: Any, activation_ranges: dict[str, tuple[float, float]]
) -> list[str]:
    """Return the operations that can't be quantized.

    Their inputs or outputs are integers or have a range that is zero or infinite.
    """
    constants = {
        output.name
        for operation in block.operations
        if operation.type == "const"
        for output in operation.outputs
    }
    invalid = {
        operation.outputs[0].name
        for operation in block.operations
        if operation.type in (*_QUANTIZED_OPS, *_FUSED_OPS)
        and any(
            name not in activation_ranges
            for name in _get_tensor_names(operation)
            if name not in constants
        )
    }
    # Coremltools also needs the range of the fused operation.
    inputs_of_invalid = {
        name
        for operation in block.operations
        if operation.type in _FUSED_OPS and operation.outputs[0].name in invalid
        for name in _get_tensor_names(operation)
    }
    return [
        operation.outputs[0].name
        for operation in block.operations
        if operation.type in _QUANTIZED_OPS
        and operation.outputs[0].name in invalid | inputs_of_invalid
    ]


def _get_tensor_names(operation: Any) -> list[str]:
    """Return the names of all named inputs and outputs of an operation."""
    return [
        *(
            argument.name
            for value in operation.inputs.values()
            for argument in value.arguments
            if argument.name
        ),
        *(output.name for output in operation.outputs),
    ]


def _get_block(spec: Any) -> Any:
    """Return the only block of the main function."""
    (block,) = spec.mlProgram.functions["main"].block_specializations.values()
    return block


def _get_op_modules(*, name: str, node_modules: dict[str, list[str]]) -> list[str]:
    """Return the modules of a Core ML operation.

    Operations have the name of their torch.export node with an optional suffix, e.g.
    "linear_1" or "linear_1_cast_fp16".
    """
    while name not in node_modules:
        name, separator, _ = name.rpartition("_")
        if not separator:
            return []
    return node_modules[name]
