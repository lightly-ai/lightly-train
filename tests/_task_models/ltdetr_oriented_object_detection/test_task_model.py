#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

from pathlib import Path
from typing import List, cast

import numpy as np
import pytest
import torch
from torch import Tensor

from lightly_train._export.onnx_helpers import TORCH_DIM_HINTS_AVAILABLE
from lightly_train._pre_post_processing.oriented_object_detection import (
    OrientedObjectDetectionPrediction,
)
from lightly_train._task_models.ltdetr_oriented_object_detection.config import (
    LTDETR_OBB_MODEL_REGISTRY,
)
from lightly_train._task_models.ltdetr_oriented_object_detection.task_model import (
    LTDETROrientedObjectDetection,
)

from ...helpers import assert_onnx_outputs_close


def _create_model(
    image_size: tuple[int, int] = (128, 128), backbone_freeze: bool = False
) -> LTDETROrientedObjectDetection:
    return LTDETROrientedObjectDetection(
        model_name="dinov3/vitt16-notpretrained-ltdetr-obb",
        classes={2: "plane", 5: "ship"},
        image_size=image_size,
        image_normalize={"mean": (0.430, 0.411, 0.296), "std": (0.213, 0.156, 0.143)},
        backbone_freeze=backbone_freeze,
        load_weights=False,
    )


@pytest.fixture()
def model() -> LTDETROrientedObjectDetection:
    return _create_model()


class TestLTDETROrientedObjectDetection:
    def test_init__roundtrip(self, model: LTDETROrientedObjectDetection) -> None:
        roundtrip_model = LTDETROrientedObjectDetection(
            **model.init_args, load_weights=False
        )
        roundtrip_model.load_state_dict(model.state_dict(), strict=True)

        assert roundtrip_model.init_args == model.init_args
        images = torch.rand(1, 3, 128, 128)
        output = model.eval()(images)
        roundtrip_output = roundtrip_model.eval()(images)
        for name, value in output.items():
            torch.testing.assert_close(roundtrip_output[name], value)

    def test_init__freeze_backbone(self) -> None:
        model = _create_model(backbone_freeze=True)

        assert not any(p.requires_grad for p in model.backbone.parameters())
        assert not model.backbone.training

    def test_init__rejects_other_channels(self) -> None:
        with pytest.raises(ValueError, match="only supports RGB images"):
            LTDETROrientedObjectDetection(
                model_name="dinov3/vitt16-notpretrained-ltdetr-obb",
                classes={0: "plane"},
                image_size=(128, 128),
                backbone_args={"in_chans": 4},
                load_weights=False,
            )

    def test_list_model_names(self) -> None:
        assert LTDETROrientedObjectDetection.list_model_names() == [
            "dinov3/vitl16-sat493m-ltdetr-obb"
        ]

    def test_config__vitl16_sat493m(self) -> None:
        config = LTDETR_OBB_MODEL_REGISTRY.get(
            alias="dinov3/vitl16-sat493m-ltdetr-obb"
        )()

        assert config.backbone_name == "dinov3/vitl16-sat493m"
        assert config.hybrid_encoder.in_channels == [1024, 1024, 1024]
        assert config.hybrid_encoder.hidden_dim == 384
        assert config.transformer.hidden_dim == 384
        assert config.transformer.dim_feedforward == 2048

    @pytest.mark.parametrize("image_size", [(128, 128), (96, 128)])
    def test_forward(self, image_size: tuple[int, int]) -> None:
        model = _create_model(image_size=image_size).eval()

        output = model(torch.rand(2, 3, *image_size))

        assert output.logits.shape == (2, 20, 2)
        assert output.boxes.shape == (2, 20, 5)

    def test_predict_batch(self, model: LTDETROrientedObjectDetection) -> None:
        images = [torch.rand(3, 24, 32), torch.rand(3, 40, 24)]

        predictions = model.predict_batch(images, threshold=0.0)

        assert len(predictions) == 2
        for prediction in predictions:
            assert isinstance(prediction, OrientedObjectDetectionPrediction)
            assert prediction.bboxes.shape == (20, 5)
            assert set(prediction.labels.tolist()) <= {2, 5}
            assert (prediction.bboxes[:, 2] >= prediction.bboxes[:, 3]).all()

    def test_predict__matches_predict_batch(
        self, model: LTDETROrientedObjectDetection
    ) -> None:
        image = torch.rand(3, 40, 24)

        single = model.predict(image, threshold=0.0)
        batched = model.predict_batch([image], threshold=0.0)[0]

        for name, value in single.items():
            torch.testing.assert_close(batched[name], value)

    @pytest.mark.requires("onnx", "onnxruntime", TORCH_DIM_HINTS_AVAILABLE)
    @pytest.mark.parametrize("image_size", [(128, 128), (96, 128)])
    def test_export_onnx__dynamic_batch_size(
        self, tmp_path: Path, image_size: tuple[int, int]
    ) -> None:
        import onnx

        model = _create_model(image_size=image_size)
        out = tmp_path / "model.onnx"
        model.export_onnx(out=out, simplify=True, verify=True)

        graph = onnx.load(out).graph
        assert [input_.name for input_ in graph.input] == ["images"]
        assert [output.name for output in graph.output] == ["logits", "boxes"]
        # Use a different batch size than during tracing.
        images = torch.randn(3, 3, *image_size)
        with torch.no_grad():
            expected = model(images)
        assert_onnx_outputs_close(_run_onnx(out, images), expected)

    def test_export_onnx__rejects_shape_overrides(
        self, model: LTDETROrientedObjectDetection, tmp_path: Path
    ) -> None:
        with pytest.raises(ValueError, match="shape_overrides is not supported"):
            model.export_onnx(
                out=tmp_path / "model.onnx",
                shape_overrides={"images": (3, None, None)},
            )


def _run_onnx(path: Path, images: Tensor) -> list[np.ndarray]:
    """Run the exported graph in ONNX Runtime on CPU."""
    import onnxruntime as ort

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return cast(List[np.ndarray], session.run(None, {"images": images.numpy()}))
