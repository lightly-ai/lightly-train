#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

import json
import platform
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
import torch
from pytest_mock import MockerFixture
from torch import Tensor
from torch.nn import Linear

from lightly_train._export import export_openvino
from lightly_train._export.export_openvino import (
    OpenVINOExportMixin,
    OpenVINOExportPolicy,
)
from lightly_train._export.onnx_helpers import TORCH_DIM_HINTS_AVAILABLE
from lightly_train._task_models.task_model import TaskModel
from lightly_train._task_models.task_model_io import (
    BaseModelOutput,
    ModelInputSpec,
    TensorSpec,
)
from lightly_train.types import PathLike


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
        self.int8_float_modules: tuple[str, ...] = ()
        self.int8_accurate = True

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

    def openvino_export_policy(self) -> OpenVINOExportPolicy:
        return OpenVINOExportPolicy(
            int8_float_modules=self.int8_float_modules,
            int8_accurate=self.int8_accurate,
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


def _num_fake_quantize(path: Path) -> int:
    import openvino as ov

    model = ov.Core().read_model(path)
    return sum(op.get_type_name() == "FakeQuantize" for op in model.get_ops())


class TestOpenVINOExportMixin:
    def test_export_openvino__rejects_invalid_precision(self, tmp_path: Path) -> None:
        with pytest.raises(
            ValueError,
            match="Invalid precision 'int4'. Must be one of 'fp32', 'fp16', 'int8'.",
        ):
            _Model().export_openvino(
                tmp_path / "model.xml",
                precision="int4",  # type: ignore[arg-type]
            )

    def test_export_openvino__int8_without_calibration_data(
        self, tmp_path: Path
    ) -> None:
        with pytest.raises(ValueError, match="'int8' requires calibration_data"):
            _Model().export_openvino(tmp_path / "model.xml", precision="int8")

    @pytest.mark.parametrize("precision", ["fp32", "fp16"])
    def test_export_openvino__calibration_data_without_int8(
        self, tmp_path: Path, precision: Any
    ) -> None:
        with pytest.raises(ValueError, match="only supported for precision 'int8'"):
            _Model().export_openvino(
                tmp_path / "model.xml", precision=precision, calibration_data=tmp_path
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

    @pytest.mark.requires("openvino")
    def test_export_openvino__nncf_not_installed(
        self, tmp_path: Path, calibration_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setitem(sys.modules, "nncf", None)
        with pytest.raises(ImportError, match=r"lightly-train\[openvino-int8\]"):
            _Model().export_openvino(
                tmp_path / "model.xml",
                precision="int8",
                calibration_data=calibration_dir,
            )

    @pytest.mark.requires("openvino", "nncf", TORCH_DIM_HINTS_AVAILABLE)
    @pytest.mark.parametrize(
        "dynamic_batch_size, expected_batch_size", [(True, -1), (False, 3)]
    )
    # run=False because the crash kills the pytest process.
    @pytest.mark.xfail(
        sys.platform.startswith("win"),
        reason="OpenVINO crashes with an illegal instruction on some CPUs.",
        run=False,
    )
    def test_export_openvino__int8(
        self,
        tmp_path: Path,
        calibration_dir: Path,
        dynamic_batch_size: bool,
        expected_batch_size: int,
    ) -> None:
        import openvino as ov

        out = tmp_path / "model.xml"
        model = _Model()
        model.export_openvino(
            out,
            precision="int8",
            calibration_data=calibration_dir,
            batch_size=3,
            dynamic_batch_size=dynamic_batch_size,
        )

        assert _num_fake_quantize(out) > 0
        assert not model.deployed
        ov_model = ov.Core().read_model(out)
        assert ov_model.input("images").partial_shape == ov.PartialShape(
            [expected_batch_size, 3, 8, 8]
        )
        assert [output.get_names() for output in ov_model.outputs] == [
            {"scores"},
            {"means"},
        ]
        for key, value in model.export_metadata().items():
            assert ov_model.get_rt_info(["model_info", key]).value == value
        # OpenVINO 2026.2 computes int8 MatMul incorrectly on ARM CPUs.
        if platform.machine() in ("x86_64", "AMD64"):
            images = model.preprocess_calibration_image("0.jpg")["images"].repeat(
                3, 1, 1, 1
            )
            scores = ov.Core().compile_model(ov_model, "CPU")(
                {"images": images.numpy()}
            )
            torch.testing.assert_close(
                torch.from_numpy(scores["scores"]),
                model(images).scores.detach(),
                atol=0.1,
                rtol=0,
            )

    @pytest.mark.requires("openvino", "nncf", TORCH_DIM_HINTS_AVAILABLE)
    @pytest.mark.parametrize("module_name", ["linear", "lin*"])
    # run=False because the crash kills the pytest process.
    @pytest.mark.xfail(
        sys.platform.startswith("win"),
        reason="OpenVINO crashes with an illegal instruction on some CPUs.",
        run=False,
    )
    def test_export_openvino__int8_float_modules(
        self, tmp_path: Path, calibration_dir: Path, module_name: str
    ) -> None:
        model = _Model()
        model.int8_float_modules = (module_name,)
        out = tmp_path / "model.xml"
        model.export_openvino(out, precision="int8", calibration_data=calibration_dir)

        assert _num_fake_quantize(out) == 0

    @pytest.mark.requires("openvino", "nncf", TORCH_DIM_HINTS_AVAILABLE)
    # run=False because the crash kills the pytest process.
    @pytest.mark.xfail(
        sys.platform.startswith("win"),
        reason="OpenVINO crashes with an illegal instruction on some CPUs.",
        run=False,
    )
    def test_export_openvino__float_modules_argument(
        self, tmp_path: Path, calibration_dir: Path
    ) -> None:
        model = _Model()
        out = tmp_path / "model.xml"
        model.export_openvino(
            out,
            precision="int8",
            calibration_data=calibration_dir,
            float_modules=["linear"],
        )
        assert _num_fake_quantize(out) == 0

        # An empty list overrides the defaults of the model.
        model.int8_float_modules = ("linear",)
        model.export_openvino(
            out, precision="int8", calibration_data=calibration_dir, float_modules=[]
        )
        assert _num_fake_quantize(out) > 0

    def test_export_openvino__int8_overflow_fix_without_int8(
        self, tmp_path: Path
    ) -> None:
        with pytest.raises(ValueError, match="int8_overflow_fix is only supported"):
            _Model().export_openvino(tmp_path / "model.xml", int8_overflow_fix=True)

    @pytest.mark.requires("openvino", "nncf", TORCH_DIM_HINTS_AVAILABLE)
    @pytest.mark.parametrize(
        "int8_overflow_fix, cpu_overflows, expected",
        [
            (None, True, "ENABLE"),
            (None, False, "FIRST_LAYER"),
            (True, False, "ENABLE"),
            (False, True, "FIRST_LAYER"),
        ],
    )
    def test_export_openvino__int8_overflow_fix(
        self,
        tmp_path: Path,
        calibration_dir: Path,
        mocker: MockerFixture,
        int8_overflow_fix: bool | None,
        cpu_overflows: bool,
        expected: str,
    ) -> None:
        import nncf

        mocker.patch.object(
            export_openvino, "_int8_overflows_on_cpu", return_value=cpu_overflows
        )
        quantize = mocker.spy(nncf, "quantize")
        _Model().export_openvino(
            tmp_path / "model.xml",
            precision="int8",
            calibration_data=calibration_dir,
            int8_overflow_fix=int8_overflow_fix,
            verify=False,
        )
        parameters = quantize.call_args.kwargs["advanced_parameters"]
        assert parameters.overflow_fix.name == expected

    def test_export_openvino__float_modules_without_int8(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="float_modules is only supported"):
            _Model().export_openvino(tmp_path / "model.xml", float_modules=["linear"])

    @pytest.mark.requires("openvino", "nncf", TORCH_DIM_HINTS_AVAILABLE)
    def test_export_openvino__int8_inaccurate_model(
        self, tmp_path: Path, calibration_dir: Path, mocker: MockerFixture
    ) -> None:
        model = _Model()
        model.int8_accurate = False
        warning = mocker.spy(export_openvino.logger, "warning")
        model.export_openvino(
            tmp_path / "model.xml",
            precision="int8",
            calibration_data=calibration_dir,
            verify=False,
        )
        warning.assert_called_once()
        assert "can reduce the accuracy" in warning.call_args.args[0]

    @pytest.mark.requires("openvino", "nncf", TORCH_DIM_HINTS_AVAILABLE)
    def test_export_openvino__int8_unknown_float_module(
        self, tmp_path: Path, calibration_dir: Path
    ) -> None:
        model = _Model()
        # Must not match the "linear" module.
        model.int8_float_modules = ("lin",)
        with pytest.raises(ValueError, match="No OpenVINO operations found .* 'lin'"):
            model.export_openvino(
                tmp_path / "model.xml",
                precision="int8",
                calibration_data=calibration_dir,
            )


def test__verify_int8_outputs(mocker: MockerFixture) -> None:
    warning = mocker.spy(export_openvino.logger, "warning")
    expected = [torch.rand(2, 10, 3)]
    # Small differences and a different query order are accepted.
    export_openvino._verify_int8_outputs(
        output_names=["boxes"], expected=expected, outputs=[expected[0].flip(1) + 0.01]
    )
    warning.assert_not_called()
    export_openvino._verify_int8_outputs(
        output_names=["boxes"], expected=expected, outputs=[expected[0] * 3]
    )
    warning.assert_called_once()
    assert "'boxes'" in warning.call_args.args[0]


@pytest.mark.parametrize(
    "output, match",
    [
        (torch.rand(2, 4), "Shape of exported output 'scores'"),
        (torch.full((2, 3), float("nan")), "'scores' is not finite"),
    ],
)
def test__verify_int8_outputs__invalid(output: Tensor, match: str) -> None:
    with pytest.raises(AssertionError, match=match):
        export_openvino._verify_int8_outputs(
            output_names=["scores"], expected=[torch.rand(2, 3)], outputs=[output]
        )


def test__relative_error__logits_use_scores() -> None:
    # Different background logits hardly change the scores.
    error = export_openvino._relative_error(
        name="logits",
        expected=torch.tensor([[[4.0], [-9.0]]]),
        output=torch.tensor([[[4.0], [-12.0]]]),
    )
    assert error < 0.01
