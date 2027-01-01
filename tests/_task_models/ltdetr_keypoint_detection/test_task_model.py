#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Literal, cast

import numpy as np
import pytest
import torch
from lightning_utilities.core.imports import RequirementCache
from pytest_mock import MockerFixture
from torch import Tensor

from lightly_train._export.onnx_helpers import (
    TORCH_DIM_HINTS_AVAILABLE,
    TORCH_ONNX_DYNAMO_AVAILABLE,
)
from lightly_train._pre_post_processing.keypoint_detection import (
    KeypointDetectionBatchOutput,
    KeypointDetectionPrediction,
)
from lightly_train._task_models.keypoint_detection_components.pose_decoder import (
    PoseTransformerDecoderLayer,
)
from lightly_train._task_models.ltdetr_keypoint_detection.task_model import (
    LTDETRKeypointDetection,
)

from ... import helpers
from ...helpers import assert_onnx_outputs_close


def _create_model(
    model_name: str = "_ltdetrv2-pose-s-notpretrained",
    image_size: tuple[int, int] = (256, 256),
    num_keypoints: int = 17,
    backbone_freeze: bool = False,
) -> LTDETRKeypointDetection:
    return LTDETRKeypointDetection(
        model_name=model_name,
        classes={2: "person", 5: "dog"},
        image_size=image_size,
        num_keypoints=num_keypoints,
        image_normalize={"mean": (0.485, 0.456, 0.406), "std": (0.229, 0.224, 0.225)},
        backbone_freeze=backbone_freeze,
        load_weights=False,
    )


@pytest.fixture()
def model() -> LTDETRKeypointDetection:
    return _create_model()


class TestLTDETRKeypointDetection:
    def test_init__roundtrip(self) -> None:
        model = _create_model(num_keypoints=3)

        roundtrip_model = LTDETRKeypointDetection(**model.init_args, load_weights=False)
        roundtrip_model.load_state_dict(model.state_dict(), strict=True)

        assert roundtrip_model.init_args == model.init_args
        images = torch.rand(1, 3, 256, 256)
        output = model.eval()(images)
        roundtrip_output = roundtrip_model.eval()(images)
        assert output.keypoints.shape == (1, 60, 3, 2)
        for name, value in output.items():
            torch.testing.assert_close(roundtrip_output[name], value)

    def test_init__rejects_non_16_patch_size(self) -> None:
        with pytest.raises(ValueError, match=r"patch_size=16"):
            LTDETRKeypointDetection(
                model_name="ltdetrv2-pose-s",
                classes={0: "person"},
                image_size=(256, 256),
                num_keypoints=17,
                patch_size=32,
                load_weights=False,
            )

    def test_init__freeze_backbone(self) -> None:
        model = _create_model(backbone_freeze=True)

        assert not any(p.requires_grad for p in model.backbone.parameters())
        assert not model.backbone.training

    def test_list_model_names(self) -> None:
        assert LTDETRKeypointDetection.list_model_names() == [
            "ltdetrv2-pose-s",
            "ltdetrv2-pose-m",
            "ltdetrv2-pose-l",
            "ltdetrv2-pose-x",
        ]

    @pytest.mark.parametrize(
        "model_name, num_layers, dim_feedforward",
        [
            ("ltdetrv2-pose-s", 3, 512),
            ("ltdetrv2-pose-m", 4, 512),
            ("ltdetrv2-pose-l", 4, 1024),
            ("ltdetrv2-pose-x", 4, 2048),
        ],
    )
    def test_forward__non_square(
        self, model_name: str, num_layers: int, dim_feedforward: int
    ) -> None:
        model = _create_model(model_name=model_name, image_size=(192, 256)).eval()

        with torch.no_grad():
            output = model(torch.rand(2, 3, 192, 256))

        assert output.logits.shape == (2, 60, 2)
        assert output.keypoints.shape == (2, 60, 17, 2)
        layers = model.decoder.decoder.layers
        assert len(layers) == num_layers
        assert isinstance(layers[0], PoseTransformerDecoderLayer)
        assert layers[0].linear1.out_features == dim_feedforward

    def test_predict_batch(self, model: LTDETRKeypointDetection) -> None:
        images = [torch.rand(3, 24, 32), torch.rand(3, 40, 24)]

        predictions = model.predict_batch(images, threshold=0.0)

        assert len(predictions) == 2
        for prediction in predictions:
            assert isinstance(prediction, KeypointDetectionPrediction)
            assert prediction.num_instances == 60
            assert prediction.keypoints.shape == (60, 17, 2)
            assert set(prediction.labels.tolist()) <= {2, 5}

    def test_predict_batch__empty(self, model: LTDETRKeypointDetection) -> None:
        with pytest.raises(ValueError, match="at least one image"):
            model.predict_batch([])

    def test_predict__matches_predict_batch(
        self, model: LTDETRKeypointDetection
    ) -> None:
        image = torch.rand(3, 40, 24)

        single = model.predict(image, threshold=0.0)
        batched = model.predict_batch([image], threshold=0.0)[0]

        for name, value in single.items():
            torch.testing.assert_close(batched[name], value)

    @pytest.mark.requires("onnx", "onnxruntime", TORCH_DIM_HINTS_AVAILABLE)
    def test_export_onnx__dynamic_batch_size(
        self, model: LTDETRKeypointDetection, tmp_path: Path
    ) -> None:
        import onnx

        out = tmp_path / "model.onnx"
        model.export_onnx(out=out, simplify=False, verify=True)

        graph = onnx.load(out).graph
        assert [input_.name for input_ in graph.input] == ["images"]
        assert [output.name for output in graph.output] == ["logits", "keypoints"]
        batch_dim = graph.input[0].type.tensor_type.shape.dim[0]
        assert batch_dim.dim_param == "batch_size"
        # TensorRT converts GridSample incorrectly.
        assert "GridSample" not in {node.op_type for node in graph.node}

        # Use a different batch size than during tracing.
        images = torch.randn(3, 3, 256, 256)
        with torch.no_grad():
            expected = model(images)
        assert_onnx_outputs_close(_run_onnx(out, images), expected)

    @pytest.mark.requires("onnx", "onnxruntime", TORCH_DIM_HINTS_AVAILABLE)
    def test_export_onnx__static_batch_size(
        self, model: LTDETRKeypointDetection, tmp_path: Path
    ) -> None:
        import onnx

        out = tmp_path / "model.onnx"
        model.export_onnx(
            out=out, batch_size=3, dynamic_batch_size=False, simplify=False
        )

        graph = onnx.load(out).graph
        assert graph.input[0].type.tensor_type.shape.dim[0].dim_value == 3

    @pytest.mark.requires("onnx", "onnxruntime", TORCH_DIM_HINTS_AVAILABLE)
    @pytest.mark.gpu
    def test_export_onnx__fp16(
        self, model: LTDETRKeypointDetection, tmp_path: Path
    ) -> None:
        import onnx

        out = tmp_path / "model.onnx"
        model.export_onnx(out=out, precision="fp16", simplify=True, verify=True)

        assert any(
            initializer.data_type == onnx.TensorProto.FLOAT16
            for initializer in onnx.load(out).graph.initializer
        )

    @pytest.mark.requires("onnx", "onnxruntime", TORCH_DIM_HINTS_AVAILABLE)
    @pytest.mark.parametrize(
        "model_name",
        [
            "ltdetrv2-pose-s",
            pytest.param("ltdetrv2-pose-m", marks=pytest.mark.long_running_test),
            pytest.param("ltdetrv2-pose-l", marks=pytest.mark.long_running_test),
            pytest.param("ltdetrv2-pose-x", marks=pytest.mark.long_running_test),
        ],
    )
    def test_export_onnx__non_square(self, model_name: str, tmp_path: Path) -> None:
        model = _create_model(model_name=model_name, image_size=(192, 256))
        out = tmp_path / "model.onnx"

        model.export_onnx(out=out, simplify=True, verify=True)

        images = torch.randn(1, 3, 192, 256)
        with torch.no_grad():
            expected = model(images)
        assert_onnx_outputs_close(_run_onnx(out, images), expected)

    @pytest.mark.requires("onnx", "onnxruntime", TORCH_DIM_HINTS_AVAILABLE)
    def test_export_onnx__matches_predict(self, tmp_path: Path) -> None:
        # Rounding differences between PyTorch and ONNX Runtime can swap queries with
        # almost equal encoder scores, which changes the predictions. The scores are at
        # least 8e-5 apart with this seed, the rounding differences are about 1e-6.
        torch.manual_seed(161)
        model = _create_model()
        image = torch.rand(3, 100, 200)
        prediction = model.predict(image, threshold=0.0)
        out = tmp_path / "model.onnx"
        model.export_onnx(out=out, simplify=False, verify=False)

        batch, metadata = model.preprocessor.preprocess(
            [image], device=torch.device("cpu"), dtype=torch.float32
        )
        logits, keypoints = (
            torch.from_numpy(output) for output in _run_onnx(out, batch)
        )
        (onnx_prediction,) = model.postprocessor.postprocess(
            raw=KeypointDetectionBatchOutput(logits=logits, keypoints=keypoints),
            metadata=metadata,
            threshold=0.0,
        )

        # The order of instances with almost equal scores can differ.
        torch.testing.assert_close(
            onnx_prediction.scores, prediction.scores, atol=1e-3, rtol=1e-2
        )
        torch.testing.assert_close(
            onnx_prediction.keypoints.mean(dim=0),
            prediction.keypoints.mean(dim=0),
            atol=0.5,
            rtol=0.0,
        )

    def test_export_onnx__rejects_shape_overrides(
        self, model: LTDETRKeypointDetection, tmp_path: Path
    ) -> None:
        with pytest.raises(ValueError, match="shape_overrides is not supported"):
            model.export_onnx(
                out=tmp_path / "model.onnx",
                shape_overrides={"images": (3, None, None)},
            )

    @pytest.mark.requires("openvino", TORCH_DIM_HINTS_AVAILABLE)
    @pytest.mark.parametrize(
        "precision, dynamic_batch_size", [("fp32", False), ("fp16", True)]
    )
    # run=False because the crash kills the pytest process.
    @pytest.mark.xfail(
        sys.platform.startswith("win"),
        reason="OpenVINO crashes with an illegal instruction on some CPUs.",
        run=False,
    )
    def test_export_openvino(
        self,
        model: LTDETRKeypointDetection,
        tmp_path: Path,
        precision: Literal["fp32", "fp16"],
        dynamic_batch_size: bool,
    ) -> None:
        import openvino as ov

        out = tmp_path / "model.xml"
        # verify=True compares the outputs to the PyTorch model.
        model.export_openvino(
            out=out,
            precision=precision,
            batch_size=3,
            dynamic_batch_size=dynamic_batch_size,
            verify=True,
        )

        compiled_model = ov.Core().compile_model(out, "CPU")
        batch_size = 1 if dynamic_batch_size else 3
        images = torch.rand(batch_size, 3, 256, 256).numpy()
        outputs = compiled_model({"images": images})
        assert outputs["logits"].shape == (batch_size, 60, 2)
        assert outputs["keypoints"].shape == (batch_size, 60, 17, 2)

    @pytest.mark.requires("openvino", "nncf", TORCH_DIM_HINTS_AVAILABLE)
    # run=False because the crash kills the pytest process.
    @pytest.mark.xfail(
        sys.platform.startswith("win"),
        reason="OpenVINO crashes with an illegal instruction on some CPUs.",
        run=False,
    )
    def test_export_openvino__int8(
        self, model: LTDETRKeypointDetection, tmp_path: Path
    ) -> None:
        import openvino as ov

        helpers.create_images(tmp_path / "images", files=2, height=64, width=64)
        out = tmp_path / "model.xml"
        model.export_openvino(
            out=out, precision="int8", calibration_data=tmp_path / "images"
        )

        ov_model = ov.Core().read_model(out)
        assert "FakeQuantize" in [op.get_type_name() for op in ov_model.get_ops()]
        outputs = ov.Core().compile_model(ov_model, "CPU")(
            {"images": torch.rand(1, 3, 256, 256).numpy()}
        )
        assert outputs["keypoints"].shape == (1, 60, 17, 2)

    @pytest.mark.requires(
        "onnx", "onnxruntime", "onnxslim", TORCH_ONNX_DYNAMO_AVAILABLE
    )
    def test_export_tensorrt__int8(
        self, model: LTDETRKeypointDetection, tmp_path: Path, mocker: MockerFixture
    ) -> None:
        """Checks the quantized ONNX model. Building the engine requires TensorRT."""
        import onnx

        export = mocker.patch(
            "lightly_train._export.export_tensorrt.tensorrt_helpers.export_tensorrt"
        )
        helpers.create_images(tmp_path / "images", files=2, height=64, width=64)
        model.export_tensorrt(
            out=tmp_path / "model.engine",
            precision="int8",
            calibration_data=tmp_path / "images",
            verify=False,
        )
        kwargs = export.call_args.kwargs
        onnx_args = {**kwargs["onnx_args"], "verify": True}
        kwargs["export_onnx_fn"](out=tmp_path / "model.onnx", **onnx_args)

        nodes = onnx.load(tmp_path / "model.onnx").graph.node
        assert "QuantizeLinear" in [node.op_type for node in nodes]

    # migraphx is installed with apt and has no package metadata.
    @pytest.mark.requires(RequirementCache(module="migraphx"), "onnx", "onnxruntime")
    @pytest.mark.gpu
    @pytest.mark.parametrize("precision", ["fp32", "fp16"])
    def test_export_migraphx(
        self,
        model: LTDETRKeypointDetection,
        tmp_path: Path,
        precision: Literal["fp32", "fp16"],
    ) -> None:
        out = tmp_path / "model.mxr"

        # verify=True compares the outputs to the PyTorch model.
        model.export_migraphx(out=out, batch_size=2, precision=precision, verify=True)

        assert out.is_file()


def _run_onnx(path: Path, images: Tensor) -> list[np.ndarray]:
    """Run the exported graph in ONNX Runtime on CPU."""
    import onnxruntime as ort

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return cast(List[np.ndarray], session.run(None, {"images": images.numpy()}))
