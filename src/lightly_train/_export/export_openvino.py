#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

import copy
import fnmatch
import logging
from abc import abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import torch
from numpy.typing import NDArray
from torch import Tensor
from torch.export import ExportedProgram

from lightly_train import _logging
from lightly_train._commands import _warnings
from lightly_train._export import calibration
from lightly_train._export.export import DynamoExportMixin
from lightly_train.types import PathLike

if TYPE_CHECKING:
    import openvino as ov

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class OpenVINOExportPolicy:
    """Task-specific OpenVINO export settings."""

    # Names of modules that stay in floating point in int8 exports. Supports "*", e.g.
    # "decoder.layers.*.cross_attn". None if the model does not support int8.
    int8_float_modules: tuple[str, ...] | None


class OpenVINOExportMixin(DynamoExportMixin):
    """Export task models with typed I/O to OpenVINO."""

    @abstractmethod
    def openvino_export_policy(self) -> OpenVINOExportPolicy: ...

    @abstractmethod
    def calibration_inputs(self, image: PathLike) -> dict[str, Tensor]:
        """Return the float32 model inputs on CPU for one image, with batch size 1."""

    @torch.no_grad()
    def export_openvino(
        self,
        out: PathLike,
        *,
        precision: Literal["fp32", "fp16", "int8"] = "fp32",
        calibration_data: PathLike | Sequence[PathLike] | None = None,
        batch_size: int = 1,
        dynamic_batch_size: bool = True,
        verify: bool = True,
    ) -> None:
        """Export the model to OpenVINO.

        Writes the model to ``out`` and the weights to a ``.bin`` file next to it. Both
        files are required for inference.

        The exported model returns the raw model outputs. Pre- and postprocessing are
        not part of it. Class names and image normalization are stored in the
        ``model_info`` section of the model's runtime info.

        Requires ``pip install "lightly-train[openvino]"``, or
        ``pip install "lightly-train[openvino-int8]"`` for "int8".

        Args:
            out:
                Path where the model will be saved. Must end in ``.xml``.
            precision:
                Precision of the exported model. Either "fp32", "fp16", or "int8".

                "fp32" and "fp16" set the precision of the stored weights. "fp16" halves
                the file size. OpenVINO selects the inference precision when the model
                is loaded, depending on the device. Set ``INFERENCE_PRECISION_HINT``
                when compiling the model to request a specific one.

                "int8" quantizes the model and requires ``calibration_data``. Modules
                that are sensitive to quantization stay in floating point.
            calibration_data:
                Path or list of paths to images and directories with images.
                Directories are searched recursively. Up to 300 images are used. Use
                images that are representative for inference, for example training
                images. Labels are not needed. Only supported for "int8".
            batch_size:
                Batch size of the model input if ``dynamic_batch_size`` is False.
            dynamic_batch_size:
                If True, the model accepts any batch size.
            verify:
                If True, run the exported model on CPU and compare its outputs to the
                PyTorch model. For "int8" only the shapes are compared and the outputs
                must be finite. Use the benchmark to measure the accuracy.

        Raises:
            ImportError:
                If OpenVINO, or NNCF for "int8", is not installed.
            ValueError:
                If ``precision`` is invalid or not supported by the model, ``out`` does
                not end in ``.xml``, or ``calibration_data`` does not match
                ``precision``.
        """
        _warnings.filter_export_warnings()
        _logging.set_up_console_logging()
        if precision not in ("fp32", "fp16", "int8"):
            raise ValueError(
                f"Invalid precision '{precision}'. Must be one of 'fp32', 'fp16', "
                "'int8'."
            )
        if precision == "int8" and calibration_data is None:
            raise ValueError("precision 'int8' requires calibration_data.")
        if precision != "int8" and calibration_data is not None:
            raise ValueError(
                "calibration_data is only supported for precision 'int8', got "
                f"precision '{precision}'."
            )
        float_modules = self.openvino_export_policy().int8_float_modules
        if precision == "int8" and float_modules is None:
            raise ValueError(
                "This model does not support precision 'int8' because it loses too much "
                "accuracy. Use 'fp32' or 'fp16' instead."
            )
        out = Path(out)
        if out.suffix != ".xml":
            raise ValueError(f"OpenVINO output path must end in '.xml', got '{out}'.")
        try:
            import openvino as ov
        except ImportError as error:
            raise ImportError(
                "OpenVINO is not installed. Install it with "
                '`pip install "lightly-train[openvino]"`.'
            ) from error
        calibration_images = None
        if calibration_data is not None:
            _check_nncf_installed()
            calibration_images = calibration.list_calibration_images(calibration_data)

        # Export a copy on CPU: OpenVINO reads the weights from CPU memory.
        exporter = copy.deepcopy(self)
        module = exporter._prepare_for_export().cpu()
        example_inputs = self.model_input_spec.example_inputs(
            batch_size=2 if dynamic_batch_size else batch_size,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
        example_output = module(**example_inputs)
        output_names = [field.name for field in fields(example_output)]
        program = exporter.export(
            batch_size=batch_size, dynamic_batch_size=dynamic_batch_size
        )

        logger.info(f"Exporting OpenVINO model to '{out}'")
        model = ov.convert_model(program)
        # The conversion drops static input dimensions.
        batch_dim = -1 if dynamic_batch_size else batch_size
        model.reshape(
            {
                name: ov.PartialShape(
                    [batch_dim, *spec.shape] if spec.is_batched else list(spec.shape)
                )
                for name, spec in self.model_input_spec.input_specs.items()
            }
        )
        for output, name in zip(model.outputs, output_names):
            output.get_tensor().set_names({name})
        for key, value in self.export_metadata().items():
            model.set_rt_info(value, ["model_info", key])
        if calibration_images is not None:
            logger.info(f"Calibrating with {len(calibration_images)} images")
            model = exporter._quantize_openvino(
                model=model,
                program=program,
                images=calibration_images,
                batch_size=1 if dynamic_batch_size else batch_size,
            )
        # Compression must be set explicitly because OpenVINO enables it by default.
        ov.save_model(model, out, compress_to_fp16=precision == "fp16")

        if verify:
            logger.info("Verifying OpenVINO model")
            compiled_model = ov.Core().compile_model(
                out, "CPU", {"INFERENCE_PRECISION_HINT": "f32"}
            )

            def run_openvino(inputs: dict[str, Tensor]) -> list[Tensor]:
                outputs = compiled_model(
                    {name: tensor.numpy() for name, tensor in inputs.items()}
                )
                return [torch.from_numpy(outputs[name]) for name in output_names]

            if precision == "int8":
                _verify_int8_outputs(
                    output_names=output_names,
                    expected=[getattr(example_output, name) for name in output_names],
                    outputs=run_openvino(example_inputs),
                )
            else:
                self._verify_export(
                    example_inputs=example_inputs, run_exported=run_openvino
                )
        logger.info(f"Successfully exported OpenVINO model to '{out}'")

    def _quantize_openvino(
        self,
        *,
        model: ov.Model,
        program: ExportedProgram,
        images: Sequence[PathLike],
        batch_size: int,
    ) -> ov.Model:
        import nncf  # type: ignore[import-not-found,import-untyped]

        def get_inputs(image: PathLike) -> dict[str, NDArray[Any]]:
            # Models with a static batch size only accept full batches.
            return {
                name: tensor.repeat(batch_size, *[1] * (tensor.ndim - 1)).numpy()
                for name, tensor in self.calibration_inputs(image).items()
            }

        float_op_names = _get_module_op_names(
            model=model,
            program=program,
            module_names=self.openvino_export_policy().int8_float_modules or (),
        )
        return nncf.quantize(
            model,
            nncf.Dataset(images, get_inputs),
            subset_size=len(images),
            # Without the transformer scheme, LT-DETR mAP drops to 0 and PicoDet loses
            # more than 2 mAP.
            model_type=nncf.ModelType.TRANSFORMER,
            ignored_scope=nncf.IgnoredScope(names=float_op_names, validate=False),
        )


def _check_nncf_installed() -> None:
    try:
        import nncf  # noqa: F401
    except ImportError as error:
        raise ImportError(
            "NNCF is not installed. It is required for int8 export. Install it with "
            '`pip install "lightly-train[openvino-int8]"`.'
        ) from error


def _get_module_op_names(
    *, model: ov.Model, program: ExportedProgram, module_names: Sequence[str]
) -> list[str]:
    """Return the names of all OpenVINO operations that belong to the given modules."""
    # OpenVINO drops the module names but keeps the torch.export node name as the first
    # part of the operation name, e.g. "linear_1/aten.linear.default/MatMul".
    node_to_modules = {
        node.name: [name for name, _ in node.meta["nn_module_stack"].values()]
        for node in program.graph.nodes
        if node.meta.get("nn_module_stack")
    }
    op_names = []
    for module_name in module_names:
        module_op_names = [
            op.get_friendly_name()
            for op in model.get_ordered_ops()
            if any(
                fnmatch.fnmatchcase(name, module_name)
                or fnmatch.fnmatchcase(name, f"{module_name}.*")
                for name in node_to_modules.get(
                    op.get_friendly_name().split("/")[0], []
                )
            )
        ]
        if not module_op_names:
            raise ValueError(
                f"No OpenVINO operations found for module '{module_name}'."
            )
        op_names.extend(module_op_names)
    return op_names


def _verify_int8_outputs(
    *,
    output_names: Sequence[str],
    expected: Sequence[Tensor],
    outputs: Sequence[Tensor],
) -> None:
    for name, expected_output, output in zip(output_names, expected, outputs):
        if output.shape != expected_output.shape:
            raise AssertionError(
                f"Shape of exported output '{name}' should be "
                f"{tuple(expected_output.shape)} but is {tuple(output.shape)}."
            )
        if not output.isfinite().all():
            raise AssertionError(f"Exported output '{name}' is not finite.")
