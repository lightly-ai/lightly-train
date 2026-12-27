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

import pytest
import torch
from pytest_mock import MockerFixture
from torch import Tensor
from torch.export import ExportedProgram

from lightly_train._export.export import assert_query_outputs_close
from lightly_train._export.export_onnx import ONNXExportMixin
from lightly_train._export.onnx_helpers import (
    TORCH_DIM_HINTS_AVAILABLE,
    TORCH_ONNX_DYNAMO_AVAILABLE,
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


@dataclass
class _LogitsOutput(BaseModelOutput):
    logits: Tensor


class _Model(TaskModel, ONNXExportMixin):
    def __init__(self) -> None:
        super().__init__(init_args=locals())
        self.weight = torch.nn.Parameter(torch.ones(()))
        self.deployed = False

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
        self.deployed = True
        return self

    def forward(self, images: Tensor) -> _Output:
        return _Output(scores=images.mean(dim=(1, 2, 3)) * self.weight)

    def verify_export_outputs(
        self, *, torch_outputs: BaseModelOutput, exported_outputs: BaseModelOutput
    ) -> None:
        assert isinstance(torch_outputs, _Output)
        assert isinstance(exported_outputs, _Output)
        torch.testing.assert_close(torch_outputs.scores, exported_outputs.scores)


@pytest.mark.requires(TORCH_ONNX_DYNAMO_AVAILABLE, TORCH_DIM_HINTS_AVAILABLE)
def test_dynamo_export_mixin__creates_strict_exported_program() -> None:
    model = _Model()

    program = model.export()

    assert isinstance(program, ExportedProgram)
    assert program.example_inputs[1]["images"].shape == (2, 3, 8, 8)


def test_onnx_export_mixin__rejects_invalid_precision(tmp_path) -> None:  # type: ignore[no-untyped-def]
    model = _Model()

    with pytest.raises(
        ValueError,
        match="Invalid precision 'bf16'. Must be one of 'fp32', 'fp16'.",
    ):
        model.export_onnx(
            tmp_path / "model.onnx",
            precision="bf16",  # type: ignore[arg-type]
        )

    assert not model.deployed


@pytest.mark.parametrize("opset_version", [16, 17])
def test_onnx_export_mixin__rejects_unsupported_opset(
    tmp_path: Path, opset_version: int
) -> None:
    model = _Model()

    with pytest.raises(ValueError, match=r"requires opset_version>=18"):
        model.export_onnx(tmp_path / "model.onnx", opset_version=opset_version)

    assert not model.deployed


@pytest.mark.requires(
    TORCH_ONNX_DYNAMO_AVAILABLE,
    TORCH_DIM_HINTS_AVAILABLE,
    "onnx",
    "onnxruntime",
)
def test_onnx_export_mixin__disables_grad(
    tmp_path: Path, mocker: MockerFixture
) -> None:
    verify = mocker.spy(_Model, "verify_export_outputs")

    _Model().export_onnx(tmp_path / "model.onnx", simplify=False, verify=True)

    assert not verify.call_args.kwargs["torch_outputs"].scores.requires_grad


@pytest.mark.requires(
    TORCH_ONNX_DYNAMO_AVAILABLE,
    TORCH_DIM_HINTS_AVAILABLE,
    "onnx",
)
def test_onnx_export_mixin__deploys_model_and_embeds_metadata(tmp_path) -> None:  # type: ignore[no-untyped-def]
    import onnx

    model = _Model()
    out = tmp_path / "model.onnx"

    model.export_onnx(out, simplify=False, verify=False)

    assert model.deployed
    model_onnx = onnx.load(str(out))
    assert [input_.name for input_ in model_onnx.graph.input] == ["images"]
    assert [output.name for output in model_onnx.graph.output] == ["scores"]
    metadata = {entry.key: entry.value for entry in model_onnx.metadata_props}
    assert "lightly_train_version" in metadata


@pytest.mark.requires(
    TORCH_ONNX_DYNAMO_AVAILABLE,
    TORCH_DIM_HINTS_AVAILABLE,
    "onnx",
    "onnxruntime",
)
@pytest.mark.parametrize("verify", [True, False])
def test_onnx_export_mixin__forwards_verify(
    tmp_path: Path, mocker: MockerFixture, verify: bool
) -> None:
    export = mocker.spy(torch.onnx, "export")

    _Model().export_onnx(tmp_path / "model.onnx", simplify=False, verify=verify)

    assert export.call_args.kwargs["verify"] is verify


@pytest.mark.requires(
    TORCH_ONNX_DYNAMO_AVAILABLE,
    TORCH_DIM_HINTS_AVAILABLE,
    "onnx",
    "onnxruntime",
)
@pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="Requires an MPS device."
)
def test_onnx_export_mixin__exports_mps_model_on_cpu(
    tmp_path: Path, mocker: MockerFixture
) -> None:
    export = mocker.spy(torch.onnx, "export")
    model = _Model().to("mps")

    model.export_onnx(tmp_path / "model.onnx", simplify=False, verify=True)

    program = export.call_args.args[0]
    assert program.example_inputs[1]["images"].device.type == "cpu"
    assert model.weight.device.type == "mps"


def test_assert_query_outputs_close__ignores_query_order_and_cancellation() -> None:
    # The values sum up to almost zero.
    scores = torch.tensor([[10.0, -10.0, 0.01]])
    exported = torch.tensor([[-10.0, 0.01, 10.02]])

    assert_query_outputs_close(
        torch_outputs=_Output(scores=scores), exported_outputs=_Output(scores=exported)
    )


@pytest.mark.parametrize(
    "exported", [[0.0, 0.0, 0.0], [10.0, -7.0, 0.01], [20.0, -20.0, 0.01]]
)
def test_assert_query_outputs_close__raises(exported: list[float]) -> None:
    with pytest.raises(AssertionError, match='failed for output "scores"'):
        assert_query_outputs_close(
            torch_outputs=_Output(scores=torch.tensor([[10.0, -10.0, 0.01]])),
            exported_outputs=_Output(scores=torch.tensor([exported])),
        )


def test_assert_query_outputs_close__logits_ignore_query_order() -> None:
    logits = torch.full((1, 300, 2), -6.0)
    logits[0, 0, 0] = 3.0

    assert_query_outputs_close(
        torch_outputs=_LogitsOutput(logits=logits),
        exported_outputs=_LogitsOutput(logits=logits.flip(1)),
    )


@pytest.mark.parametrize("exported_class", [None, 1])
def test_assert_query_outputs_close__raises_for_lost_detection(
    exported_class: int | None,
) -> None:
    logits = torch.full((1, 300, 2), -6.0)
    exported = logits.clone()
    logits[0, 0, 0] = 3.0
    if exported_class is not None:
        exported[0, 0, exported_class] = 3.0

    with pytest.raises(AssertionError, match="failed for the scores"):
        assert_query_outputs_close(
            torch_outputs=_LogitsOutput(logits=logits),
            exported_outputs=_LogitsOutput(logits=exported),
        )
