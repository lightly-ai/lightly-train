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

import numpy as np
import pytest
import torch
from pytest_mock import MockerFixture
from torch import Tensor
from torch.nn import Linear

from lightly_train._export import export_coreml
from lightly_train._export.export_coreml import CoreMLExportMixin
from lightly_train._export.onnx_helpers import TORCH_DIM_HINTS_AVAILABLE
from lightly_train._task_models.task_model import TaskModel
from lightly_train._task_models.task_model_io import (
    BaseModelOutput,
    ModelInputSpec,
    TensorSpec,
)
from lightly_train.types import PathLike

requires_macos = pytest.mark.skipif(
    sys.platform != "darwin", reason="Core ML models only run on macOS."
)


@dataclass
class _Output(BaseModelOutput):
    scores: Tensor
    means: Tensor


class _Model(TaskModel, CoreMLExportMixin):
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

    def preprocess_calibration_image(self, image: PathLike) -> dict[str, Tensor]:
        generator = torch.Generator().manual_seed(int(Path(image).stem))
        return {"images": torch.rand(1, 3, 8, 8, generator=generator)}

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


@pytest.fixture
def calibration_dir(tmp_path: Path) -> Path:
    path = tmp_path / "calibration"
    path.mkdir()
    for i in range(4):
        (path / f"{i}.jpg").touch()
    return path


def _op_types(path: Path) -> list[str]:
    import coremltools as ct

    spec = ct.models.MLModel(str(path), skip_model_load=True).get_spec()
    return [operation.type for operation in export_coreml._get_block(spec).operations]


class TestCoreMLExportMixin:
    def test_export_coreml__invalid_suffix(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="must end in '.mlpackage'"):
            _Model().export_coreml(tmp_path / "model.onnx")

    def test_export_coreml__not_installed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setitem(sys.modules, "coremltools", None)
        with pytest.raises(ImportError, match=r"lightly-train\[coreml\]"):
            _Model().export_coreml(tmp_path / "model.mlpackage")

    @pytest.mark.requires("coremltools")
    def test_export_coreml__int8_requires_macos(
        self, tmp_path: Path, calibration_dir: Path, mocker: MockerFixture
    ) -> None:
        mocker.patch("sys.platform", "linux")
        with pytest.raises(RuntimeError, match="requires macOS"):
            _Model().export_coreml(
                tmp_path / "model.mlpackage",
                precision="int8",
                calibration_data=calibration_dir,
            )

    @pytest.mark.requires("coremltools", TORCH_DIM_HINTS_AVAILABLE)
    def test_export_coreml(self, tmp_path: Path) -> None:
        import coremltools as ct

        out = tmp_path / "model.mlpackage"
        model = _Model().half().train()
        model.export_coreml(out, precision="fp32", batch_size=2)

        # The original model is not modified.
        assert model.training
        assert not model.deployed
        assert model.linear.weight.dtype == torch.float16
        coreml_model = ct.models.MLModel(str(out), skip_model_load=True)
        description = coreml_model.get_spec().description
        assert [x.name for x in description.input] == ["images"]
        assert list(description.input[0].type.multiArrayType.shape) == [2, 3, 8, 8]
        assert [x.name for x in description.output] == ["scores", "means"]
        metadata = dict(coreml_model.user_defined_metadata)
        assert model.export_metadata().items() <= metadata.items()
        # Insertion order defines the internal class indices, so it must be preserved.
        assert list(json.loads(metadata["classes"])) == ["1", "0"]

    @requires_macos
    @pytest.mark.requires("coremltools", TORCH_DIM_HINTS_AVAILABLE)
    def test_export_coreml__verify_detects_mismatch(
        self, tmp_path: Path, mocker: MockerFixture
    ) -> None:
        mocker.patch.object(
            _Model, "verify_export_outputs", side_effect=AssertionError("mismatch")
        )
        with pytest.raises(AssertionError, match="mismatch"):
            _Model().export_coreml(tmp_path / "model.mlpackage", precision="fp32")

    @requires_macos
    @pytest.mark.requires("coremltools", TORCH_DIM_HINTS_AVAILABLE)
    @pytest.mark.parametrize("batch_size", [1, 3])
    def test_export_coreml__int8(
        self, tmp_path: Path, calibration_dir: Path, batch_size: int
    ) -> None:
        import coremltools as ct

        out = tmp_path / "model.mlpackage"
        model = _Model()
        model.export_coreml(
            out,
            precision="int8",
            calibration_data=calibration_dir,
            batch_size=batch_size,
        )

        assert "quantize" in _op_types(out)
        images = model.preprocess_calibration_image("0.jpg")["images"].repeat(
            batch_size, 1, 1, 1
        )
        outputs = ct.models.MLModel(str(out)).predict({"images": images.numpy()})
        torch.testing.assert_close(
            torch.from_numpy(outputs["scores"]),
            model(images).scores.detach(),
            atol=0.1,
            rtol=0,
        )

    @requires_macos
    @pytest.mark.requires("coremltools", TORCH_DIM_HINTS_AVAILABLE)
    def test_export_coreml__int8_float_modules(
        self, tmp_path: Path, calibration_dir: Path
    ) -> None:
        out = tmp_path / "model.mlpackage"
        _Model().export_coreml(
            out,
            precision="int8",
            calibration_data=calibration_dir,
            float_modules=["lin*"],
        )
        assert "quantize" not in _op_types(out)


@requires_macos
@pytest.mark.requires("coremltools", TORCH_DIM_HINTS_AVAILABLE)
def test__get_activation_ranges__uses_all_inputs(tmp_path: Path) -> None:
    import coremltools as ct

    out = tmp_path / "model.mlpackage"
    _Model().export_coreml(out, precision="fp32")
    # The largest values are not in the last input.
    ranges = export_coreml._get_activation_ranges(
        model=ct.models.MLModel(str(out)),
        inputs=[
            {"images": np.full((1, 3, 8, 8), value, dtype=np.float32)}
            for value in (-5, 7, 1)
        ],
    )
    assert ranges["images"] == (-5, 7)


def test__get_op_modules() -> None:
    node_modules = {"linear": ["a"], "linear_1": ["b"]}
    assert export_coreml._get_op_modules(
        name="linear_1_cast_fp16", node_modules=node_modules
    ) == ["b"]
    assert export_coreml._get_op_modules(
        name="linear_cast_fp16", node_modules=node_modules
    ) == ["a"]
    assert export_coreml._get_op_modules(name="x_0", node_modules=node_modules) == []


@pytest.mark.parametrize(
    "range_, expected",
    [
        ((-1.0, 2.0), True),
        ((3.0, 4.0), True),
        ((0.0, 0.0), False),
        ((0.0, 1e-4), False),
        ((-1.0, float("inf")), False),
        ((-6e4, 6e4), False),
        ((float("nan"), float("nan")), False),
    ],
)
def test__is_quantizable(range_: tuple[float, float], expected: bool) -> None:
    assert export_coreml._is_quantizable(range_) == expected
