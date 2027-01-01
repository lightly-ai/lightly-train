#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

import copy
import json
import logging
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import fields
from typing import Callable

import torch
from torch import Tensor
from torch.export import ExportedProgram

import lightly_train
from lightly_train._export.onnx_helpers import check_model_input_spec_requirements
from lightly_train._license import LICENSE_INFO
from lightly_train._task_models import task_model_io
from lightly_train._task_models.task_model import TaskModel
from lightly_train._task_models.task_model_io import BaseModelOutput, ModelInputSpec

logger = logging.getLogger(__name__)

# Int8 models with a small mAP loss have errors below 0.2, broken models above 2.
MAX_RELATIVE_ERROR = 0.5


class DynamoExportMixin(ABC):
    """Shared torch.export (Dynamo) support for task models with a declared I/O spec."""

    @property
    @abstractmethod
    def model_input_spec(self) -> ModelInputSpec: ...

    @abstractmethod
    def verify_export_outputs(
        self,
        *,
        torch_outputs: BaseModelOutput,
        exported_outputs: BaseModelOutput,
    ) -> None:
        """Raise an AssertionError if the exported model outputs are not close."""

    def export_metadata(self) -> dict[str, str]:
        """Return standard metadata embedded in the exported model."""
        metadata = {
            "lightly_train_version": lightly_train.__version__,
            "license_info": LICENSE_INFO,
        }
        image_normalize = getattr(self, "image_normalize", None)
        if image_normalize is not None:
            metadata["image_normalize"] = json.dumps(image_normalize, sort_keys=True)
        classes = getattr(self, "classes", None)
        if classes is not None:
            # Task models use insertion order to assign internal class indices.
            metadata["classes"] = json.dumps(classes)
        model_name = getattr(self, "init_args", {}).get("model_name")
        if model_name is not None:
            metadata["model_name"] = str(model_name)
        return metadata

    def export(
        self,
        *,
        batch_size: int = 1,
        dynamic_batch_size: bool = True,
        shape_overrides: dict[str, tuple[int | None, ...]] | None = None,
    ) -> ExportedProgram:
        """Capture the model with the strict torch.export API."""
        check_model_input_spec_requirements()
        if not isinstance(self, TaskModel):
            raise TypeError(
                "DynamoExportMixin can only be used with TaskModel subclasses."
            )

        module: TaskModel = self
        module.eval()
        first_parameter = next(module.parameters(), None)
        device = (
            first_parameter.device
            if first_parameter is not None
            else torch.device("cpu")
        )
        dtype = first_parameter.dtype if first_parameter is not None else None
        example_inputs = self.model_input_spec.example_inputs(
            batch_size=2 if dynamic_batch_size else batch_size,
            device=device,
            dtype=dtype,
            shape_overrides=shape_overrides,
        )
        return torch.export.export(
            module,
            args=(),
            kwargs=example_inputs,
            dynamic_shapes=self.model_input_spec.dynamic_shapes(
                dynamic_batch_size=dynamic_batch_size
            ),
            strict=True,
        )

    def _prepare_for_export(self) -> TaskModel:
        """Switch the model to eval, float32, and deploy mode."""
        if not isinstance(self, TaskModel):
            raise TypeError(
                f"{type(self).__name__} must be a TaskModel subclass to be exported."
            )
        module: TaskModel = self
        module.eval()
        # Trace in FP32: LT-DETR contains FP32 decoder regions and converts to FP16
        # safely after export.
        module.to(torch.float32)
        module.deploy()
        return module

    def _verify_export(
        self,
        *,
        example_inputs: dict[str, Tensor],
        run_exported: Callable[[dict[str, Tensor]], list[Tensor]],
        warn_only: bool = False,
    ) -> None:
        """Compare the exported model against a float32 CPU reference.

        If ``warn_only`` is True, large differences only log a warning. Use it for
        models that run in lower precision.

        ``run_exported`` receives the example inputs on CPU and returns the outputs of
        the exported model in the field order of the task model output.
        """
        if not isinstance(self, TaskModel):
            raise TypeError(
                f"{type(self).__name__} must be a TaskModel subclass to be exported."
            )
        cpu_inputs = {
            name: tensor.detach().cpu() for name, tensor in example_inputs.items()
        }
        reference_model = copy.deepcopy(self).cpu().to(torch.float32).eval()
        reference_model.deploy()
        reference_output = reference_model(
            **{
                name: tensor.to(torch.float32) if tensor.is_floating_point() else tensor
                for name, tensor in cpu_inputs.items()
            }
        )
        reference_values, context = task_model_io._model_output_flatten(
            reference_output
        )
        exported_values = run_exported(cpu_inputs)
        if len(exported_values) != len(reference_values):
            raise AssertionError(
                f"Number of exported outputs should be {len(reference_values)} but is "
                f"{len(exported_values)}"
            )
        if warn_only:
            _verify_low_precision_outputs(
                output_names=[field.name for field in fields(reference_output)],
                expected=reference_values,
                outputs=exported_values,
            )
            return
        exported_output = task_model_io._model_output_unflatten(
            exported_values, context, output_type=type(reference_output)
        )
        self.verify_export_outputs(
            torch_outputs=reference_output, exported_outputs=exported_output
        )


def assert_query_outputs_close(
    *, torch_outputs: BaseModelOutput, exported_outputs: BaseModelOutput
) -> None:
    """Assert that outputs of shape ``(B, num_queries, ...)`` are close.

    Outputs are summed over the queries because their order can differ. Positive and
    negative values are summed separately, otherwise they can cancel out and a relative
    tolerance is meaningless.

    For ``logits``, the sorted sigmoid scores of every class are also compared. The sums
    are dominated by background queries and don't show missing detections.
    """
    for output_name, output_torch in torch_outputs.items():
        output_torch = output_torch.float()
        output_exported = exported_outputs[output_name].float()
        # The minimum scale corresponds to an absolute tolerance of 5e-3.
        scale = output_torch.abs().sum(dim=1).clamp(min=5e-2)
        for sign in (1, -1):
            torch.testing.assert_close(
                (sign * output_exported).relu().sum(dim=1) / scale,
                (sign * output_torch).relu().sum(dim=1) / scale,
                msg=lambda message: (
                    f'Export validation failed for output "{output_name}": {message}'
                ),
                equal_nan=True,
                check_device=False,
                check_layout=False,
                atol=1e-1,
                rtol=0.0,
            )
        if output_name == "logits":
            torch.testing.assert_close(
                output_exported.sigmoid().sort(dim=1, descending=True).values,
                output_torch.sigmoid().sort(dim=1, descending=True).values,
                msg=lambda message: (
                    f"Export validation failed for the scores: {message}"
                ),
                equal_nan=True,
                check_device=False,
                check_layout=False,
                atol=1e-1,
                rtol=0.0,
            )


def get_node_modules(program: ExportedProgram) -> dict[str, list[str]]:
    """Return the names of the modules that each node of the program belongs to."""
    return {
        node.name: [name for name, _ in node.meta["nn_module_stack"].values()]
        for node in program.graph.nodes
        if node.meta.get("nn_module_stack")
    }


def _verify_low_precision_outputs(
    *,
    output_names: Sequence[str],
    expected: Sequence[Tensor],
    outputs: Sequence[Tensor],
) -> None:
    """Raise if outputs are invalid and warn if they differ a lot from the expected."""
    for name, expected_output, output in zip(output_names, expected, outputs):
        if output.shape != expected_output.shape:
            raise AssertionError(
                f"Shape of exported output '{name}' should be "
                f"{tuple(expected_output.shape)} but is {tuple(output.shape)}."
            )
        # fp16 models can return -inf for suppressed logits.
        if not output[output != -torch.inf].isfinite().all():
            raise AssertionError(f"Exported output '{name}' is not finite.")
        error = _relative_error(name=name, expected=expected_output, output=output)
        if error > MAX_RELATIVE_ERROR:
            logger.warning(
                f"Output '{name}' of the exported model differs a lot from the original "
                f"model on this device (relative error {error:.2f}). The predictions "
                "are probably wrong. Measure the accuracy on the target device before "
                "using the model."
            )


def _relative_error(*, name: str, expected: Tensor, output: Tensor) -> float:
    expected, output = expected.float(), output.float()
    if name == "logits":
        expected, output = expected.sigmoid(), output.sigmoid()
    if expected.ndim > 2:
        # The order of the queries can differ.
        expected, output = expected.sort(dim=1).values, output.sort(dim=1).values
    difference = (output - expected).abs().sum()
    return float(difference / expected.abs().sum().clamp(min=1e-6))
