#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch
from pytest_mock import MockerFixture
from torch import Tensor
from torch.nn import Linear

from lightly_train._export.export_openvino import OpenVINOExportMixin
from lightly_train._export.onnx_helpers import TORCH_DIM_HINTS_AVAILABLE
from lightly_train._task_models.task_model import TaskModel
from lightly_train._task_models.task_model_io import (
    BaseModelOutput,
    ModelInputSpec,
    TensorSpec,
)


@dataclass
class _Output(BaseModelOutput):
    scores: Tensor
    means: Tensor


class _Model(TaskModel, OpenVINOExportMixin):
    def __init__(self) -> None:
        super().__init__(init_args=locals())
        self.classes = {1: "person", 0: "car"}
        self.linear = Linear(64, 32)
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
        x = self.linear(images.flatten(2))
        return _Output(scores=x, means=x.mean(dim=(1, 2)))

    def verify_export_outputs(
        self, *, torch_outputs: BaseModelOutput, exported_outputs: BaseModelOutput
    ) -> None:
        assert isinstance(torch_outputs, _Output)
        assert isinstance(exported_outputs, _Output)
        torch.testing.assert_close(
            torch_outputs.scores, exported_outputs.scores, atol=1e-2, rtol=1e-2
        )
        torch.testing.assert_close(
            torch_outputs.means, exported_outputs.means, atol=1e-2, rtol=1e-2
        )


class TestOpenVINOExportMixin:
    def test_export_openvino__rejects_invalid_precision(self, tmp_path: Path) -> None:
        with pytest.raises(
            ValueError,
            match="Invalid precision 'int8'. Must be one of 'fp32', 'fp16'.",
        ):
            _Model().export_openvino(
                tmp_path / "model.xml",
                precision="int8",  # type: ignore[arg-type]
            )

    def test_export_openvino__rejects_invalid_suffix(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="must end in '.xml'"):
            _Model().export_openvino(tmp_path / "model.onnx")

    def test_export_openvino__not_installed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setitem(sys.modules, "openvino", None)
        with pytest.raises(ImportError, match=r"lightly-train\[openvino\]"):
            _Model().export_openvino(tmp_path / "model.xml")

    @pytest.mark.requires("openvino", TORCH_DIM_HINTS_AVAILABLE)
    @pytest.mark.parametrize(
        "dynamic_batch_size, expected_batch_size", [(True, -1), (False, 3)]
    )
    def test_export_openvino__names_and_shapes(
        self, tmp_path: Path, dynamic_batch_size: bool, expected_batch_size: int
    ) -> None:
        import openvino as ov

        out = tmp_path / "model.xml"
        _Model().export_openvino(
            out, batch_size=3, dynamic_batch_size=dynamic_batch_size
        )

        model = ov.Core().read_model(out)
        assert [input_.get_names() for input_ in model.inputs] == [{"images"}]
        assert model.input("images").partial_shape == ov.PartialShape(
            [expected_batch_size, 3, 8, 8]
        )
        assert [output.get_names() for output in model.outputs] == [
            {"scores"},
            {"means"},
        ]

    @pytest.mark.requires("openvino", TORCH_DIM_HINTS_AVAILABLE)
    def test_export_openvino__metadata(self, tmp_path: Path) -> None:
        import openvino as ov

        out = tmp_path / "model.xml"
        model = _Model()
        model.export_openvino(out)

        ov_model = ov.Core().read_model(out)
        for key, value in model.export_metadata().items():
            assert ov_model.get_rt_info(["model_info", key]).value == value
        classes = ov_model.get_rt_info(["model_info", "classes"]).value
        # Insertion order defines the internal class indices, so it must be preserved.
        assert list(json.loads(classes).items()) == [("1", "person"), ("0", "car")]

    @pytest.mark.requires("openvino", TORCH_DIM_HINTS_AVAILABLE)
    def test_export_openvino__precision(self, tmp_path: Path) -> None:
        model = _Model()
        model.export_openvino(tmp_path / "fp32.xml", precision="fp32")
        model.export_openvino(tmp_path / "fp16.xml", precision="fp16")

        weights_size = model.linear.weight.numel() * 4
        assert (tmp_path / "fp32.bin").stat().st_size >= weights_size
        assert (tmp_path / "fp16.bin").stat().st_size < weights_size

    @pytest.mark.requires("openvino", TORCH_DIM_HINTS_AVAILABLE)
    def test_export_openvino__does_not_modify_model(self, tmp_path: Path) -> None:
        model = _Model().half().train()
        model.export_openvino(tmp_path / "model.xml")

        assert model.training
        assert not model.deployed
        assert model.linear.weight.dtype == torch.float16

    @pytest.mark.requires("openvino", TORCH_DIM_HINTS_AVAILABLE)
    def test_export_openvino__verify_detects_mismatch(
        self, tmp_path: Path, mocker: MockerFixture
    ) -> None:
        verify = mocker.patch.object(
            _Model, "verify_export_outputs", side_effect=AssertionError("mismatch")
        )
        model = _Model()
        model.export_openvino(tmp_path / "model.xml", verify=False)
        verify.assert_not_called()
        with pytest.raises(AssertionError, match="mismatch"):
            model.export_openvino(tmp_path / "model.xml", verify=True)
