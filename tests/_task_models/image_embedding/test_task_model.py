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
from typing import Literal

import pytest
import torch
from lightning_utilities.core.imports import RequirementCache
from pytest_mock import MockerFixture

import lightly_train
from lightly_train._checkpoint import Checkpoint
from lightly_train._export.onnx_helpers import (
    TORCH_DIM_HINTS_AVAILABLE,
    TORCH_ONNX_DYNAMO_AVAILABLE,
)
from lightly_train._models import package_helpers
from lightly_train._models.embedding_model import EmbeddingModel
from lightly_train._pre_post_processing.image_embedding import (
    ImageEmbeddingBatchOutput,
)
from lightly_train._task_models.image_embedding.task_model import ImageEmbedding

from ... import helpers

_EXPORT_MODELS = ["torchvision/resnet18", "dinov3/vitt16", "dinov3/convnext-tiny"]


class TestImageEmbedding:
    @pytest.mark.parametrize("embed_dim, expected_dim", [(None, 512), (16, 16)])
    def test_forward__matches_embedding_model(
        self, embed_dim: int | None, expected_dim: int
    ) -> None:
        model = _get_model("torchvision/resnet18", embed_dim=embed_dim)
        images = torch.rand(2, 3, 224, 224)
        with torch.no_grad():
            embeddings = model(images).embeddings
            expected = model.embedding_model(images).flatten(start_dim=1)
        assert model.embed_dim == expected_dim
        assert embeddings.shape == (2, expected_dim)
        torch.testing.assert_close(embeddings, expected)

    @pytest.mark.parametrize("l2_normalize", [False, True])
    def test_predict__matches_predict_batch(self, l2_normalize: bool) -> None:
        model = _get_model("torchvision/resnet18")
        images = [torch.rand(3, 50, 80), torch.rand(3, 300, 200)]
        batch = model.predict_batch(images, l2_normalize=l2_normalize)
        assert len(batch) == 2
        for image, prediction in zip(images, batch):
            single = model.predict(image, l2_normalize=l2_normalize)
            assert single.embedding.shape == (512,)
            torch.testing.assert_close(
                single.embedding, prediction.embedding, atol=1e-4, rtol=1e-4
            )
            is_unit_norm = abs(single.embedding.norm().item() - 1) < 1e-4
            assert is_unit_norm == l2_normalize

    def test_predict__l2_normalizes_by_default(self) -> None:
        model = _get_model("torchvision/resnet18")
        image = torch.rand(3, 32, 32)
        torch.testing.assert_close(
            model.predict(image).embedding,
            model.predict(image, l2_normalize=True).embedding,
        )

    def test_predict__multi_channel(self) -> None:
        model = _get_model("dinov3/vitt16", num_channels=4)
        assert model.predict(torch.rand(4, 32, 32)).embedding.shape == (192,)
        with pytest.raises(ValueError, match="Image has 3 channels"):
            model.predict(torch.rand(3, 32, 32))

    def test_predict__sets_eval_mode(self) -> None:
        model = _get_model("torchvision/resnet18")
        model.train()
        model.predict(torch.rand(3, 32, 32))
        assert not model.training

    @pytest.mark.requires(TORCH_DIM_HINTS_AVAILABLE)
    def test_model_input_spec(self) -> None:
        model = _get_model("dinov3/vitt16", num_channels=4)
        spec = model.model_input_spec
        assert list(spec.input_specs) == ["images"]
        assert spec.input_specs["images"].shape == (4, 224, 224)

    def test_verify_export_outputs(self) -> None:
        model = _get_model("torchvision/resnet18")
        embeddings = torch.rand(2, 512)
        model.verify_export_outputs(
            torch_outputs=ImageEmbeddingBatchOutput(embeddings),
            exported_outputs=ImageEmbeddingBatchOutput(
                (embeddings + 0.01 * torch.rand(2, 512)).half()
            ),
        )

    @pytest.mark.parametrize("case", ["reordered", "one_image_wrong", "nan"])
    def test_verify_export_outputs__fails(self, case: str) -> None:
        model = _get_model("torchvision/resnet18")
        embeddings = torch.rand(2, 512)
        exported = embeddings.clone()
        if case == "reordered":
            exported = exported.flip(1)
        elif case == "one_image_wrong":
            exported[1] = torch.rand(512)
        else:
            exported[1, 0] = float("nan")
        with pytest.raises(AssertionError, match="Export validation failed"):
            model.verify_export_outputs(
                torch_outputs=ImageEmbeddingBatchOutput(embeddings),
                exported_outputs=ImageEmbeddingBatchOutput(exported),
            )

    @pytest.mark.requires("onnx", "onnxruntime", "onnxslim", TORCH_DIM_HINTS_AVAILABLE)
    @pytest.mark.parametrize("model_name", _EXPORT_MODELS)
    def test_export_onnx(self, model_name: str, tmp_path: Path) -> None:
        import onnx
        import onnxruntime as ort

        model = _get_model(model_name, embed_dim=16)
        out = tmp_path / "model.onnx"
        model.export_onnx(out)

        # Not supported by MIGraphX.
        op_types = {node.op_type for node in onnx.load(out).graph.node}
        assert op_types.isdisjoint({"Loop", "SequenceEmpty"})

        session = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
        assert [output.name for output in session.get_outputs()] == ["embeddings"]
        # Use a different batch size than the one used for tracing.
        images = torch.rand(3, 3, 224, 224)
        embeddings = session.run(None, {"images": images.numpy()})[0]
        with torch.no_grad():
            expected = model(images).embeddings
        torch.testing.assert_close(
            torch.from_numpy(embeddings), expected, atol=5e-3, rtol=1e-1
        )

    @pytest.mark.requires("onnx", "onnxruntime", TORCH_DIM_HINTS_AVAILABLE)
    def test_export_onnx__static_batch_size(self, tmp_path: Path) -> None:
        import onnx

        out = tmp_path / "model.onnx"
        _get_model("torchvision/resnet18").export_onnx(
            out, batch_size=3, dynamic_batch_size=False, simplify=False
        )
        shape = onnx.load(out).graph.input[0].type.tensor_type.shape
        assert [dim.dim_value for dim in shape.dim] == [3, 3, 224, 224]

    @pytest.mark.requires("openvino", TORCH_DIM_HINTS_AVAILABLE)
    @pytest.mark.parametrize("model_name", _EXPORT_MODELS)
    @pytest.mark.parametrize("precision", ["fp32", "fp16"])
    # run=False because the crash kills the pytest process.
    @pytest.mark.xfail(
        sys.platform.startswith("win"),
        reason="OpenVINO crashes with an illegal instruction on some CPUs.",
        run=False,
    )
    def test_export_openvino(
        self, model_name: str, precision: Literal["fp32", "fp16"], tmp_path: Path
    ) -> None:
        import openvino as ov

        out = tmp_path / "model.xml"
        # verify=True compares the outputs to the PyTorch model.
        _get_model(model_name, embed_dim=16).export_openvino(
            out, precision=precision, verify=True
        )
        compiled_model = ov.Core().compile_model(out, "CPU")
        outputs = compiled_model({"images": torch.rand(3, 3, 224, 224).numpy()})
        assert outputs["embeddings"].shape == (3, 16)

    @pytest.mark.requires("openvino", "nncf", TORCH_DIM_HINTS_AVAILABLE)
    @pytest.mark.parametrize("model_name", _EXPORT_MODELS)
    # run=False because the crash kills the pytest process.
    @pytest.mark.xfail(
        sys.platform.startswith("win"),
        reason="OpenVINO crashes with an illegal instruction on some CPUs.",
        run=False,
    )
    def test_export_openvino__int8(self, model_name: str, tmp_path: Path) -> None:
        import openvino as ov

        helpers.create_images(tmp_path / "images", files=2, height=64, width=64)
        out = tmp_path / "model.xml"
        _get_model(model_name, embed_dim=16).export_openvino(
            out=out, precision="int8", calibration_data=tmp_path / "images"
        )

        ov_model = ov.Core().read_model(out)
        assert "FakeQuantize" in [op.get_type_name() for op in ov_model.get_ops()]
        outputs = ov.Core().compile_model(ov_model, "CPU")(
            {"images": torch.rand(1, 3, 224, 224).numpy()}
        )
        assert outputs["embeddings"].shape == (1, 16)

    @pytest.mark.requires(
        "onnx", "onnxruntime", "onnxslim", TORCH_ONNX_DYNAMO_AVAILABLE
    )
    @pytest.mark.parametrize("model_name", _EXPORT_MODELS)
    def test_export_tensorrt__int8(
        self, model_name: str, tmp_path: Path, mocker: MockerFixture
    ) -> None:
        """Checks the quantized ONNX model. Building the engine requires TensorRT."""
        import onnx

        export = mocker.patch(
            "lightly_train._export.export_tensorrt.tensorrt_helpers.export_tensorrt"
        )
        helpers.create_images(tmp_path / "images", files=2, height=64, width=64)
        model = _get_model(model_name, embed_dim=16)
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
    @pytest.mark.parametrize("model_name", _EXPORT_MODELS)
    @pytest.mark.parametrize("precision", ["fp32", "fp16"])
    def test_export_migraphx(
        self, model_name: str, precision: Literal["fp32", "fp16"], tmp_path: Path
    ) -> None:
        import migraphx  # type: ignore[import-not-found]
        import numpy as np

        model = _get_model(model_name, embed_dim=16)
        out = tmp_path / "model.mxr"
        model.export_migraphx(out, precision=precision, batch_size=2)

        images = torch.rand(2, 3, 224, 224)
        with torch.no_grad():
            expected = model.cpu()(images).embeddings
        program = migraphx.load(str(out))
        outputs = program.run({"images": migraphx.argument(images.numpy())})
        assert len(outputs) == 1
        torch.testing.assert_close(
            torch.from_numpy(np.array(outputs[0])).float(),
            expected,
            atol=2e-2,
            rtol=1e-1,
        )

    @pytest.mark.requires(TORCH_DIM_HINTS_AVAILABLE)
    def test_export__dinov2_not_supported(self) -> None:
        model = _get_model("dinov2/_vittest14")
        with pytest.raises(NotImplementedError, match="DINOv2"):
            model.export()


def test_load_model__after_pretrain(tmp_path: Path) -> None:
    out = tmp_path / "out"
    data = tmp_path / "data"
    helpers.create_images(image_dir=data, files=4)
    lightly_train.pretrain(
        out=out,
        data=data,
        model="torchvision/resnet18",
        method="simclr",
        embed_dim=8,
        batch_size=4,
        num_workers=0,
        epochs=1,
        accelerator="cpu",
        transform_args={"normalize": {"mean": (0.1, 0.2, 0.3), "std": (0.4, 0.5, 0.6)}},
    )
    checkpoint_path = out / "checkpoints" / "last.ckpt"

    model = lightly_train.load_model(checkpoint_path, device="cpu")

    assert isinstance(model, ImageEmbedding)
    assert not model.training
    assert model.image_normalize == {"mean": (0.1, 0.2, 0.3), "std": (0.4, 0.5, 0.6)}
    expected = Checkpoint.from_path(
        checkpoint_path
    ).lightly_train.models.embedding_model.state_dict()
    actual = model.embedding_model.state_dict()
    assert actual.keys() == expected.keys()
    for name in expected:
        torch.testing.assert_close(actual[name], expected[name])
    assert model.predict(data / "0.png").embedding.shape == (8,)

    with pytest.raises(ValueError, match="last.ckpt"):
        lightly_train.load_model(out / "exported_models" / "exported_last.pt")


def _get_model(
    model: str, embed_dim: int | None = None, num_channels: int = 3
) -> ImageEmbedding:
    wrapped_model = package_helpers.get_wrapped_model(
        model=model, num_input_channels=num_channels, load_weights=False
    )
    return ImageEmbedding(
        embedding_model=EmbeddingModel(wrapped_model, embed_dim=embed_dim),
        image_normalize={"mean": (0.5,) * num_channels, "std": (0.5,) * num_channels},
    ).eval()
