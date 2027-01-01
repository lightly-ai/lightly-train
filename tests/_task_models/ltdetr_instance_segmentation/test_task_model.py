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
from torch import Tensor, nn

from lightly_train._export.onnx_helpers import (
    TORCH_DIM_HINTS_AVAILABLE,
    TORCH_ONNX_DYNAMO_AVAILABLE,
)
from lightly_train._pre_post_processing.instance_segmentation import (
    InstanceSegmentationBatchOutput,
    InstanceSegmentationPrediction,
)
from lightly_train._task_models.ltdetr_instance_segmentation.task_model import (
    LTDETRInstanceSegmentation,
)

from ... import helpers
from ...helpers import assert_onnx_outputs_close


def _is_module_frozen(m: nn.Module) -> bool:
    return all(not param.requires_grad for param in m.parameters())


@pytest.fixture()
def model() -> LTDETRInstanceSegmentation:
    return LTDETRInstanceSegmentation(
        model_name="ltdetrv2-seg-s",
        classes={0: "background", 1: "car"},
        image_size=(256, 256),
        patch_size=16,
        image_normalize={"mean": (0.485, 0.456, 0.406), "std": (0.229, 0.224, 0.225)},
        backbone_freeze=False,
        backbone_weights=None,
        backbone_args=None,
        load_weights=False,
    )


def test_task_model_init_args_roundtrip_preserves_patch_size() -> None:
    model = LTDETRInstanceSegmentation(
        model_name="ltdetrv2-seg-s",
        classes={0: "background", 1: "car"},
        image_size=(64, 64),
        patch_size=16,
        image_normalize=None,
        backbone_freeze=False,
        backbone_weights=None,
        backbone_args=None,
        load_weights=False,
    )

    assert model.init_args["patch_size"] == 16

    roundtrip_model = LTDETRInstanceSegmentation(
        **model.init_args,
        load_weights=False,
    )
    assert roundtrip_model.init_args == model.init_args
    assert roundtrip_model.init_args["patch_size"] == 16


def test_load_train_state_dict__uses_ema_weights(
    model: LTDETRInstanceSegmentation,
) -> None:
    state_dict = {
        f"ema_model.model.{name}": param.detach().clone()
        for name, param in model.state_dict().items()
    }

    incompatible = model.load_train_state_dict(state_dict)

    assert incompatible.missing_keys == []
    assert incompatible.unexpected_keys == []


def test_load_train_state_dict__falls_back_to_model_weights(
    model: LTDETRInstanceSegmentation,
) -> None:
    state_dict = {
        f"model.{name}": param.detach().clone()
        for name, param in model.state_dict().items()
    }

    incompatible = model.load_train_state_dict(state_dict)

    assert incompatible.missing_keys == []
    assert incompatible.unexpected_keys == []


def test_predict_batch__returns_predictions_in_original_size(
    model: LTDETRInstanceSegmentation,
) -> None:
    images = [torch.rand(3, 24, 32), torch.rand(3, 40, 24)]

    predictions = model.predict_batch(images=images, threshold=0.0)

    assert len(predictions) == 2
    for prediction, image in zip(predictions, images):
        assert isinstance(prediction, InstanceSegmentationPrediction)
        assert prediction.num_instances == model.num_top_queries
        assert prediction.masks.dtype == torch.bool
        assert prediction.masks.shape[-2:] == image.shape[-2:]
        # All predicted labels must be valid class IDs from ``classes``.
        assert set(prediction.labels.tolist()).issubset(set(model.classes))


def test_predict_batch__rejects_empty_input(model: LTDETRInstanceSegmentation) -> None:
    with pytest.raises(ValueError, match="at least one image"):
        model.predict_batch([])


def test_predict__matches_predict_batch(model: LTDETRInstanceSegmentation) -> None:
    image = torch.rand(3, 40, 24)

    single = model.predict(image, threshold=0.0)
    batched = model.predict_batch([image], threshold=0.0)[0]

    for name in ("labels", "bboxes", "masks", "scores"):
        torch.testing.assert_close(single[name], batched[name])


@pytest.mark.parametrize(
    "batch_size, expected_batch_sizes", [(None, [5]), (2, [2, 2, 1]), (8, [5])]
)
def test_predict_sahi_batch__splits_raw_outputs_per_image(
    batch_size: int | None,
    expected_batch_sizes: list[int],
    mocker: MockerFixture,
) -> None:
    model = LTDETRInstanceSegmentation(
        model_name="_ltdetrv2-seg-s-notpretrained",
        classes={3: "class_3", 5: "class_5"},
        image_size=(64, 64),
        load_weights=False,
    )
    # With overlap=0.0 the 64x64 image yields one tile (2 rows: global + tile) and the
    # 64x128 image yields two tiles (3 rows). Every row has one confident instance
    # that covers one quadrant of the row.
    rows = [
        (0, 10.0, (0, 0)),  # image 0, global
        (1, 9.0, (1, 1)),  # image 0, tile (0, 0)
        (1, 8.0, (0, 0)),  # image 1, global
        (0, 7.0, (1, 1)),  # image 1, tile (0, 0)
        (1, 6.0, (0, 0)),  # image 1, tile (64, 0)
    ]
    logits = torch.full((len(rows), model.num_top_queries, 2), -10.0)
    boxes = torch.zeros(len(rows), model.num_top_queries, 4)
    mask_logits = torch.full((len(rows), model.num_top_queries, 16, 16), -10.0)
    for row, (class_index, logit, (y, x)) in enumerate(rows):
        logits[row, 0, class_index] = logit
        mask_logits[row, 0, 8 * y : 8 * (y + 1), 8 * x : 8 * (x + 1)] = 10.0
    raw = InstanceSegmentationBatchOutput(
        logits=logits, boxes=boxes, mask_logits=mask_logits
    )
    batch_sizes: list[int] = []

    def forward(images: Tensor) -> InstanceSegmentationBatchOutput:
        start = sum(batch_sizes)
        end = start + len(images)
        batch_sizes.append(len(images))
        return InstanceSegmentationBatchOutput(
            **{name: value[start:end] for name, value in raw.items()}
        )

    mocker.patch.object(model, "forward", side_effect=forward)

    output = model.predict_sahi_batch(
        [torch.zeros(3, 64, 64), torch.zeros(3, 64, 128)],
        overlap=0.0,
        batch_size=batch_size,
    )

    assert batch_sizes == expected_batch_sizes
    assert len(output) == 2
    torch.testing.assert_close(output[0].labels, torch.tensor([3, 5]))
    torch.testing.assert_close(output[0].scores, torch.tensor([10.0, 9.0]).sigmoid())
    # Boxes are the tight inclusive boxes of the masks in original image coordinates.
    torch.testing.assert_close(
        output[0].bboxes,
        torch.tensor([[0.0, 0.0, 31.0, 31.0], [32.0, 32.0, 63.0, 63.0]]),
    )
    assert output[0].masks.shape == (2, 64, 64)
    torch.testing.assert_close(output[1].labels, torch.tensor([5, 3, 5]))
    torch.testing.assert_close(
        output[1].bboxes,
        torch.tensor(
            [
                [0.0, 0.0, 63.0, 31.0],
                [32.0, 32.0, 63.0, 63.0],
                [64.0, 0.0, 95.0, 31.0],
            ]
        ),
    )
    assert output[1].masks.shape == (3, 64, 128)


def test_predict_sahi__no_instances(model: LTDETRInstanceSegmentation) -> None:
    prediction = model.predict_sahi(torch.rand(3, 300, 200), threshold=1.0)

    assert prediction.num_instances == 0
    assert prediction.bboxes.shape == (0, 4)
    assert prediction.masks.shape == (0, 300, 200)


def test_predict_sahi__rejects_invalid_batch_size(
    model: LTDETRInstanceSegmentation,
) -> None:
    with pytest.raises(ValueError, match="batch_size"):
        model.predict_sahi(torch.rand(3, 64, 64), batch_size=0)


# ---------------------------------------------------------------------------
# EdgeCrafter (ECViT) backbone tests
# ---------------------------------------------------------------------------
#
# The ECViT backbones are exposed under the ``edgecrafter/`` package prefix
# (e.g. ``edgecrafter/ecvitt-ltdetr-seg``) and are dispatched inside the EdgeCrafter
# LTDETR task model. These tests verify the wiring without depending on the
# pretrained weight download.


ECVIT_LTDETR_SEG_MODEL_NAMES = [
    "edgecrafter/ecvitt-ltdetr-seg",
    "edgecrafter/ecvittplus-ltdetr-seg",
    "edgecrafter/ecvits-ltdetr-seg",
    "edgecrafter/ecvitsplus-ltdetr-seg",
]


@pytest.mark.parametrize("model_name", ECVIT_LTDETR_SEG_MODEL_NAMES)
def test_is_supported_model__ecvit(model_name: str) -> None:
    assert LTDETRInstanceSegmentation.is_supported_model(model_name) is True


@pytest.mark.parametrize("model_name", ECVIT_LTDETR_SEG_MODEL_NAMES)
def test_parse_model_name__ecvit(model_name: str) -> None:
    parsed = LTDETRInstanceSegmentation.parse_model_name(model_name)
    assert parsed["package_name"] == "edgecrafter"
    assert parsed["model_name"] == model_name
    assert parsed["backbone_name"] in {
        "ecvitt",
        "ecvittplus",
        "ecvits",
        "ecvitsplus",
    }


@pytest.mark.parametrize("model_name", ECVIT_LTDETR_SEG_MODEL_NAMES)
def test_task_model__ecvit_rejects_non_16_patch_size(model_name: str) -> None:
    # The ECViT-NN ConvPyramidPatchEmbed only supports patch_size=16. The task
    # model must reject any other value with a ValueError naming the constraint;
    # otherwise ``config.resolve_auto`` would build strides at the wrong scale
    # and anchors would be misaligned.
    with pytest.raises(ValueError, match=r"patch_size=16"):
        LTDETRInstanceSegmentation(
            model_name=model_name,
            classes={0: "background", 1: "car"},
            image_size=(256, 256),
            patch_size=32,
            load_weights=False,
        )


# ---------------------------------------------------------------------------
# Short LT-DETRv2 alias tests
# ---------------------------------------------------------------------------
#
# ``ltdetrv2-{s,m,l,x}`` is a public alias that resolves to the canonical
# EdgeCrafter (ECViT) LT-DETR object-detection model name. These tests verify
# that the alias is accepted by ``is_supported_model`` and resolves to the
# correct canonical name in ``parse_model_name``.

LTDETR_V2_SEG_ALIAS_MODEL_NAMES = [
    "ltdetrv2-seg-s",
    "ltdetrv2-seg-m",
    "ltdetrv2-seg-l",
    "ltdetrv2-seg-x",
]

LTDETR_V2_SEG_ALIAS_TO_CANONICAL: dict[str, str] = {
    "ltdetrv2-seg-s": "edgecrafter/ecvitt-ltdetr-seg",
    "ltdetrv2-seg-m": "edgecrafter/ecvittplus-ltdetr-seg",
    "ltdetrv2-seg-l": "edgecrafter/ecvits-ltdetr-seg",
    "ltdetrv2-seg-x": "edgecrafter/ecvitsplus-ltdetr-seg",
}


@pytest.mark.parametrize("model_name", LTDETR_V2_SEG_ALIAS_MODEL_NAMES)
def test_is_supported_model__ltdetrv2_alias(model_name: str) -> None:
    assert LTDETRInstanceSegmentation.is_supported_model(model_name) is True


@pytest.mark.parametrize(
    ("alias", "canonical"),
    list(LTDETR_V2_SEG_ALIAS_TO_CANONICAL.items()),
)
def test_parse_model_name__ltdetrv2_alias(alias: str, canonical: str) -> None:
    parsed = LTDETRInstanceSegmentation.parse_model_name(alias)
    assert parsed["package_name"] == "edgecrafter"
    assert parsed["model_name"] == canonical
    expected_backbone_name = canonical
    if expected_backbone_name.startswith("edgecrafter/"):
        expected_backbone_name = expected_backbone_name[len("edgecrafter/") :]
    if expected_backbone_name.endswith("-ltdetr-seg"):
        expected_backbone_name = expected_backbone_name[: -len("-ltdetr-seg")]
    assert parsed["backbone_name"] == expected_backbone_name


def test_list_model_names__includes_ltdetrv2_aliases() -> None:
    names = LTDETRInstanceSegmentation.list_model_names()
    for alias in LTDETR_V2_SEG_ALIAS_MODEL_NAMES:
        assert alias in names, f"Expected alias {alias!r} in list_model_names()"


@pytest.mark.parametrize(
    "model_name",
    [
        "edgecrafter/ecvitt-ltdetr-seg",
        "edgecrafter/ecvittplus-ltdetr-seg",
        "edgecrafter/ecvits-ltdetr-seg",
        "edgecrafter/ecvitsplus-ltdetr-seg",
        "edgecrafter/ecvitt-ltdetr-seg-coco",
        "edgecrafter/ecvittplus-ltdetr-seg-coco",
        "edgecrafter/ecvits-ltdetr-seg-coco",
        "edgecrafter/ecvitsplus-ltdetr-seg-coco",
        "edgecrafter/_ecvittest-ltdetr-seg",
    ],
)
def test_list_model_names__excludes_legacy_names(model_name: str) -> None:
    assert model_name not in LTDETRInstanceSegmentation.list_model_names()
    # Existing checkpoints store the legacy names.
    assert LTDETRInstanceSegmentation.is_supported_model(model_name)
    assert LTDETRInstanceSegmentation.parse_model_name(model_name)["package_name"] == (
        "edgecrafter"
    )


def test_freeze_backbone_on_init() -> None:
    model = LTDETRInstanceSegmentation(
        model_name="ltdetrv2-seg-s",
        classes={0: "background", 1: "car"},
        image_size=(64, 64),
        patch_size=16,
        image_normalize=None,
        backbone_freeze=True,
        backbone_weights=None,
        backbone_args=None,
        load_weights=False,
    )

    assert _is_module_frozen(model.backbone)
    assert not model.backbone.training


@pytest.mark.parametrize("training", [True, False])
def test__forward_train__returns_masks(training: bool) -> None:
    # Validation computes the losses in eval mode and needs the masks as well.
    model = LTDETRInstanceSegmentation(
        model_name="_ltdetrv2-seg-s-notpretrained",
        classes={0: "background", 1: "car"},
        image_size=(256, 256),
        load_weights=False,
    )
    model.train(training)

    outputs = model._forward_train(torch.rand(2, 3, 256, 256))

    assert outputs["pred_masks"].shape == (2, model.num_top_queries, 64, 64)
    assert ("aux_outputs" in outputs) == training


@pytest.mark.requires("onnx", "onnxruntime", TORCH_DIM_HINTS_AVAILABLE)
def test_export_onnx__dynamic_batch_size(
    model: LTDETRInstanceSegmentation, tmp_path: Path
) -> None:
    import onnx

    out = tmp_path / "model.onnx"
    model.export_onnx(out=out, simplify=False, verify=True)

    onnx_model = onnx.load(out)
    assert [input_.name for input_ in onnx_model.graph.input] == ["images"]
    assert [output.name for output in onnx_model.graph.output] == [
        "logits",
        "boxes",
        "mask_logits",
    ]
    input_batch_dim = onnx_model.graph.input[0].type.tensor_type.shape.dim[0]
    assert input_batch_dim.dim_param == "batch_size"

    # The graph must not contain a GridSample op: TensorRT converts it incorrectly
    # for the deformable-attention sampling shared with object detection, so
    # deployment swaps it for a gather-based bilinear equivalent.
    op_types = {node.op_type for node in onnx_model.graph.node}
    assert "GridSample" not in op_types

    # Use a batch size (3) different from the one used during tracing (2).
    inputs = torch.randn(3, 3, 256, 256)
    with torch.no_grad():
        torch_outputs = model(inputs)
    assert_onnx_outputs_close(_run_onnx(out, inputs), torch_outputs)


@pytest.mark.requires("onnx", "onnxruntime", TORCH_DIM_HINTS_AVAILABLE)
def test_export_onnx__static_batch_size(
    model: LTDETRInstanceSegmentation, tmp_path: Path
) -> None:
    import onnx

    out = tmp_path / "model.onnx"
    model.export_onnx(
        out=out, batch_size=3, dynamic_batch_size=False, simplify=False, verify=True
    )

    onnx_model = onnx.load(out)
    input_batch_dim = onnx_model.graph.input[0].type.tensor_type.shape.dim[0]
    assert input_batch_dim.dim_value == 3


@pytest.mark.requires("onnx", "onnxruntime", TORCH_DIM_HINTS_AVAILABLE)
@pytest.mark.gpu
def test_export_onnx__fp16(model: LTDETRInstanceSegmentation, tmp_path: Path) -> None:
    import onnx

    out = tmp_path / "model.onnx"
    model.export_onnx(out=out, precision="fp16", simplify=True, verify=True)

    model_onnx = onnx.load(str(out))
    # Verify the model has fp16 tensors.
    has_fp16 = any(
        init.data_type == onnx.TensorProto.FLOAT16
        for init in model_onnx.graph.initializer
    )
    assert has_fp16


@pytest.mark.requires("onnx", "onnxruntime", TORCH_DIM_HINTS_AVAILABLE)
@pytest.mark.parametrize(
    "model_name",
    [
        "ltdetrv2-seg-s",
        pytest.param("ltdetrv2-seg-m", marks=pytest.mark.long_running_test),
        pytest.param("ltdetrv2-seg-l", marks=pytest.mark.long_running_test),
        pytest.param("ltdetrv2-seg-x", marks=pytest.mark.long_running_test),
    ],
)
def test_export_onnx__aliases_and_non_square(model_name: str, tmp_path: Path) -> None:
    # Every registered alias (s/m/l/x uses a different encoder/transformer
    # config) must export at a non-square, non-default image size.
    model = LTDETRInstanceSegmentation(
        model_name=model_name,
        classes={0: "background", 1: "car"},
        image_size=(192, 256),
        patch_size=16,
        image_normalize={"mean": (0.485, 0.456, 0.406), "std": (0.229, 0.224, 0.225)},
        load_weights=False,
    )

    out = tmp_path / "model.onnx"
    model.export_onnx(out=out, simplify=True, verify=True)

    inputs = torch.randn(1, 3, 192, 256)
    with torch.no_grad():
        torch_outputs = model(inputs)
    assert torch_outputs.mask_logits.shape[-2:] == (48, 64)
    assert_onnx_outputs_close(_run_onnx(out, inputs), torch_outputs)


@pytest.mark.requires("onnx", "onnxruntime", TORCH_DIM_HINTS_AVAILABLE)
def test_export_onnx__matches_predict(
    model: LTDETRInstanceSegmentation, tmp_path: Path
) -> None:
    # The exported graph with the model's pre- and postprocessor must reproduce
    # ``predict``. The order of near-tied random scores can differ between backends,
    # so the predictions are compared order-invariantly.
    image = torch.rand(3, 100, 200)
    prediction = model.predict(image, threshold=0.0)
    out = tmp_path / "model.onnx"
    model.export_onnx(out=out, simplify=False, verify=False)

    batch, metadata = model.preprocessor.preprocess(
        [image], device=torch.device("cpu"), dtype=torch.float32
    )
    logits, boxes, mask_logits = (
        torch.from_numpy(output) for output in _run_onnx(out, batch)
    )
    (onnx_prediction,) = model.postprocessor.postprocess(
        raw=InstanceSegmentationBatchOutput(
            logits=logits, boxes=boxes, mask_logits=mask_logits
        ),
        metadata=metadata,
        threshold=0.0,
    )

    assert onnx_prediction.num_instances == prediction.num_instances
    torch.testing.assert_close(
        onnx_prediction.scores, prediction.scores, atol=1e-3, rtol=1e-2
    )
    assert onnx_prediction.masks.shape == prediction.masks.shape
    onnx_area = int(onnx_prediction.masks.sum())
    area = int(prediction.masks.sum())
    assert abs(onnx_area - area) <= max(1, round(0.01 * area))


def test_export_onnx__rejects_shape_overrides(
    model: LTDETRInstanceSegmentation, tmp_path: Path
) -> None:
    with pytest.raises(
        ValueError,
        match="shape_overrides is not supported for LT-DETR instance segmentation.",
    ):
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
    model: LTDETRInstanceSegmentation,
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
    outputs = compiled_model({"images": torch.rand(batch_size, 3, 256, 256).numpy()})
    num_queries = model.num_top_queries
    assert outputs["logits"].shape == (batch_size, num_queries, 2)
    assert outputs["boxes"].shape == (batch_size, num_queries, 4)
    assert outputs["mask_logits"].shape == (batch_size, num_queries, 64, 64)


@pytest.mark.requires("openvino", "nncf", TORCH_DIM_HINTS_AVAILABLE)
# run=False because the crash kills the pytest process.
@pytest.mark.xfail(
    sys.platform.startswith("win"),
    reason="OpenVINO crashes with an illegal instruction on some CPUs.",
    run=False,
)
def test_export_openvino__int8(
    model: LTDETRInstanceSegmentation, tmp_path: Path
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
    assert outputs["mask_logits"].shape == (1, model.num_top_queries, 64, 64)


@pytest.mark.requires("onnx", "onnxruntime", "onnxslim", TORCH_ONNX_DYNAMO_AVAILABLE)
def test_export_tensorrt__int8(
    model: LTDETRInstanceSegmentation, tmp_path: Path, mocker: MockerFixture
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
    model: LTDETRInstanceSegmentation,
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
