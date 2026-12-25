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
from dataclasses import fields
from pathlib import Path
from typing import Literal

import torch
from torch import Tensor

from lightly_train import _logging
from lightly_train._commands import _warnings
from lightly_train._export.export import DynamoExportMixin
from lightly_train.types import PathLike

logger = logging.getLogger(__name__)


class OpenVINOExportMixin(DynamoExportMixin):
    """Export task models with typed I/O to OpenVINO."""

    @torch.no_grad()
    def export_openvino(
        self,
        out: PathLike,
        *,
        precision: Literal["fp32", "fp16"] = "fp32",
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

        Requires ``pip install "lightly-train[openvino]"``.

        Args:
            out:
                Path where the model will be saved. Must end in ``.xml``.
            precision:
                Precision of the stored weights. Either "fp32" or "fp16". "fp16" halves
                the file size. OpenVINO selects the inference precision when the model
                is loaded, depending on the device. Set ``INFERENCE_PRECISION_HINT``
                when compiling the model to request a specific one.
            batch_size:
                Batch size of the model input if ``dynamic_batch_size`` is False.
            dynamic_batch_size:
                If True, the model accepts any batch size.
            verify:
                If True, run the exported model on CPU and compare its outputs to the
                PyTorch model.

        Raises:
            ImportError: If OpenVINO is not installed.
            ValueError: If ``precision`` is invalid or ``out`` does not end in ``.xml``.
        """
        _warnings.filter_export_warnings()
        _logging.set_up_console_logging()
        if precision not in ("fp32", "fp16"):
            raise ValueError(
                f"Invalid precision '{precision}'. Must be one of 'fp32', 'fp16'."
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

        # Export a copy on CPU: OpenVINO reads the weights from CPU memory.
        exporter = copy.deepcopy(self)
        module = exporter._prepare_for_export().cpu()
        example_inputs = self.model_input_spec.example_inputs(
            batch_size=2 if dynamic_batch_size else batch_size,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
        output_names = [field.name for field in fields(module(**example_inputs))]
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

            self._verify_export(
                example_inputs=example_inputs, run_exported=run_openvino
            )
        logger.info(f"Successfully exported OpenVINO model to '{out}'")
