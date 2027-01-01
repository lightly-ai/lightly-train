#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any, Literal

import pytest
import torch
from lightning_fabric import Fabric
from lightning_utilities.core.imports import RequirementCache
from pytest_mock import MockerFixture
from torch import nn
from torch.optim.lr_scheduler import LinearLR

from lightly_train._data.yolo_object_detection_dataset import (
    YOLOObjectDetectionDataArgs,
)
from lightly_train._export.onnx_helpers import (
    TORCH_DIM_HINTS_AVAILABLE,
    TORCH_ONNX_DYNAMO_AVAILABLE,
)
from lightly_train._metrics.detection.task_metric import ObjectDetectionTaskMetricArgs
from lightly_train._models.dinov2_vit.dinov2_vit_src.configs import (
    MODELS as DINOV2_MODELS,
)
from lightly_train._models.dinov3.dinov3_package import (
    MODEL_NAME_TO_INFO as DINOV3_MODEL_NAME_TO_INFO,
)
from lightly_train._pre_post_processing.object_detection import (
    ObjectDetectionBatchOutput,
    ObjectDetectionMetadata,
)
from lightly_train._task_models.ltdetr_components.config import (
    DFINETransformerConfig,
    RTDETRTransformerv2Config,
)
from lightly_train._task_models.ltdetr_components.dino_vit_wrapper import (
    DINOSTAs,
)
from lightly_train._task_models.ltdetr_components.flat_cosine import (
    FlatCosineLRScheduler,
)
from lightly_train._task_models.ltdetr_components.rtdetrv2_decoder import (
    RTDETRTransformerv2,
)
from lightly_train._task_models.ltdetr_object_detection.config import (
    LTDETR_MODEL_REGISTRY,
)
from lightly_train._task_models.ltdetr_object_detection.task_model import (
    LTDETR_DEFAULT_IMAGE_NORMALIZE,
    LTDETRObjectDetection,
    _resolve_transformer_config,
)
from lightly_train._task_models.ltdetr_object_detection.train_model import (
    DINOv2LTDETRObjectDetectionTrainArgsV2,
    LTDETRObjectDetectionTrain,
    LTDETRObjectDetectionTrainArgs,
    LTDETRv2ObjectDetectionLargeTrainArgs,
)
from lightly_train._task_models.ltdetr_object_detection.transforms import (
    LTDETRObjectDetectionTrainTransform,
    LTDETRObjectDetectionTrainTransformArgs,
    LTDETRObjectDetectionValTransformArgs,
    LTDETRv2ObjectDetectionTrainTransform,
)
from lightly_train._visualize import object_detection
from lightly_train.types import ObjectDetectionBatch

from ... import helpers
from ...helpers import assert_onnx_outputs_close


def _is_module_frozen(m: nn.Module) -> bool:
    return all(not param.requires_grad for param in m.parameters())


def _create_train_model(
    train_model_args: LTDETRObjectDetectionTrainArgs,
    *,
    model_name: str = "dinov3/vitt16-notpretrained-ltdetr",
    model_init_args: dict[str, Any] | None = None,
) -> LTDETRObjectDetectionTrain:
    data_args = YOLOObjectDetectionDataArgs(
        path=Path("/tmp/data"),
        train=Path("train") / "images",
        val=Path("val") / "images",
        names={0: "class_0", 1: "class_1"},
    )
    train_model_args.resolve_auto(
        total_steps=1000,
        gradient_accumulation_steps=1,
        num_batches_per_epoch_per_device=100,
        model_name=model_name,
        model_init_args={} if model_init_args is None else model_init_args,
        data_args=data_args,
    )
    train_transform_args = LTDETRObjectDetectionTrainTransformArgs()
    train_transform_args.resolve_auto(model_init_args={})
    val_transform_args = LTDETRObjectDetectionValTransformArgs()
    val_transform_args.resolve_auto(model_init_args={})

    train_model = LTDETRObjectDetectionTrain(
        model_name=model_name,
        model_args=train_model_args,
        data_args=data_args,
        train_transform_args=train_transform_args,
        val_transform_args=val_transform_args,
        metric_args=ObjectDetectionTaskMetricArgs(),
        load_weights=False,
        gradient_accumulation_steps=1,
    )
    return train_model


@pytest.fixture()
def dummy_yolo_detection_data_args() -> YOLOObjectDetectionDataArgs:
    return YOLOObjectDetectionDataArgs(
        path=Path("/tmp/data"),
        train=Path("train") / "images",
        val=Path("val") / "images",
        names={0: "class_0", 1: "class_1"},
    )


@pytest.mark.parametrize("use_ema_model", [True, False])
def test_load_train_state_dict__from_exported(use_ema_model: bool) -> None:
    model_args = LTDETRObjectDetectionTrainArgs(use_ema_model=use_ema_model)
    train_model = _create_train_model(model_args)
    task_model = train_model.model
    state_dict = train_model.get_export_state_dict()
    task_model.load_train_state_dict(state_dict)


def test_load_train_state_dict__no_ema_weights() -> None:
    model_args = LTDETRObjectDetectionTrainArgs(use_ema_model=True)
    train_model = _create_train_model(model_args)
    task_model = train_model.model
    state_dict = train_model.state_dict()
    # Drop all EMA weights from the state dict. This is for backwards compatibility
    # with older checkpoints. The model should still be able to load the weights by
    # copying the non-EMA weights to the EMA model.
    state_dict = {k: v for k, v in state_dict.items() if not k.startswith("ema_model.")}
    task_model.load_train_state_dict(state_dict)


@pytest.mark.parametrize("should_freeze", [True, False])
def test_freeze_backbone_on_set_train_mode(should_freeze: bool) -> None:
    model_args = LTDETRObjectDetectionTrainArgs(
        use_ema_model=True,
        backbone_freeze=should_freeze,
    )
    train_model = _create_train_model(model_args)
    task_model_backbone = train_model.model.backbone
    assert isinstance(task_model_backbone, nn.Module), "Backbone should be a nn.Module"

    train_model.set_train_mode()

    assert _is_module_frozen(task_model_backbone) == should_freeze, (
        f"Backbone should be frozen: {should_freeze}, but got frozen={_is_module_frozen(task_model_backbone)}"
    )
    assert not task_model_backbone.training == should_freeze, (
        "Backbone should be in eval mode after set_train_mode()"
    )


@pytest.mark.parametrize(
    ("model_name", "expected_patch_size"),
    [("dinov3/vitt16-ltdetr-coco", 16), ("dinov3/convnext-tiny-ltdetr-coco", None)],
)
def test_resolve_auto__uses_vit_model_name(
    model_name: str,
    expected_patch_size: int | str,
    dummy_yolo_detection_data_args: YOLOObjectDetectionDataArgs,
) -> None:
    model_args = LTDETRObjectDetectionTrainArgs()

    model_args.resolve_auto(
        total_steps=1000,
        gradient_accumulation_steps=1,
        num_batches_per_epoch_per_device=100,
        model_name=model_name,
        model_init_args={},
        data_args=dummy_yolo_detection_data_args,
    )

    assert model_args.patch_size == expected_patch_size


@pytest.mark.parametrize(
    "model_name",
    ["ltdetrv2-s", "ltdetrv2-m", "ltdetrv2-l", "ltdetrv2-x"],
)
def test_resolve_auto__uses_ltdetrv2_alias(
    model_name: str,
    dummy_yolo_detection_data_args: YOLOObjectDetectionDataArgs,
) -> None:
    # Regression test for TRN-2187: ``resolve_auto`` runs before the task-model
    # constructor canonicalizes short LT-DETRv2 aliases, so it must resolve
    # them itself (via ``parse_model_name``) rather than raising
    # ``Unable to resolve patch_size='auto'``. All aliases map to EdgeCrafter
    # (ECViT) backbones with a fixed patch_size of 16.
    model_args = LTDETRObjectDetectionTrainArgs()

    model_args.resolve_auto(
        total_steps=1000,
        gradient_accumulation_steps=1,
        num_batches_per_epoch_per_device=100,
        model_name=model_name,
        model_init_args={},
        data_args=dummy_yolo_detection_data_args,
    )

    assert model_args.patch_size == 16


@pytest.mark.parametrize(
    ("model_name", "expected_patch_size"),
    [("dinov3/vitt16-ltdetr-coco", 36), ("dinov3/convnext-tiny-ltdetr-coco", 47)],
)
def test_resolve_auto__uses_model_init_args_patch_size(
    model_name: str,
    expected_patch_size: int,
    dummy_yolo_detection_data_args: YOLOObjectDetectionDataArgs,
) -> None:
    model_args = LTDETRObjectDetectionTrainArgs()

    model_args.resolve_auto(
        total_steps=1000,
        gradient_accumulation_steps=1,
        num_batches_per_epoch_per_device=100,
        model_name=model_name,
        model_init_args={"patch_size": expected_patch_size},
        data_args=dummy_yolo_detection_data_args,
    )

    assert model_args.patch_size == expected_patch_size


@pytest.mark.parametrize(
    ("model_name", "expected_patch_size"),
    [("dinov3/vitt16-ltdetr-coco", 36), ("dinov3/convnext-tiny-ltdetr-coco", 47)],
)
def test_resolve_auto__uses_model_explicit_patch_size_arg(
    model_name: str,
    expected_patch_size: int,
    dummy_yolo_detection_data_args: YOLOObjectDetectionDataArgs,
) -> None:
    model_args = LTDETRObjectDetectionTrainArgs(patch_size=expected_patch_size)

    model_args.resolve_auto(
        total_steps=1000,
        gradient_accumulation_steps=1,
        num_batches_per_epoch_per_device=100,
        model_name=model_name,
        model_init_args={},
        data_args=dummy_yolo_detection_data_args,
    )

    assert model_args.patch_size == expected_patch_size


def test_dino_legacy_backbone_prefix_is_remapped() -> None:
    state_dict = {"backbone.backbone.mask_token": torch.ones(1)}

    DINOSTAs._remap_legacy_keys(nn.Module(), state_dict, "backbone.")

    assert "backbone._model_wrapper._model.mask_token" in state_dict
    assert "backbone.backbone.mask_token" not in state_dict


def test_checkpoint_roundtrip__rtdetrv2_decoder_preserved_when_not_explicit() -> None:
    # Legacy checkpoints do not store ``decoder_name``. In that case the train
    # args must resolve it from the registered architecture before loading weights.
    model_name = "dinov3/vitt16-notpretrained-ltdetr"

    # Source: an old-style RTDETRv2 checkpoint.
    source_args = LTDETRObjectDetectionTrainArgs(
        decoder_name="rtdetrv2",
        use_ema_model=False,
    )
    source_train_model = _create_train_model(
        source_args,
        model_name=model_name,
    )
    checkpoint_model_init_args = dict(source_train_model.get_task_model().init_args)
    assert checkpoint_model_init_args["decoder_name"] == "rtdetrv2"
    checkpoint_model_init_args.pop("decoder_name")
    checkpoint_state_dict = source_train_model.state_dict()

    # Pick a stable decoder tensor to compare before/after the round trip.
    decoder_keys = sorted(k for k in checkpoint_state_dict if "decoder" in k)
    assert decoder_keys, "expected at least one decoder tensor in the state dict"
    source_decoder_tensor = checkpoint_state_dict[decoder_keys[0]].clone()

    # Target: the user does not explicitly set ``decoder_name`` and the legacy
    # checkpoint does not contain it either.
    target_args = LTDETRObjectDetectionTrainArgs(use_ema_model=False)
    target_train_model = _create_train_model(
        target_args,
        model_name=model_name,
        model_init_args=dict(checkpoint_model_init_args),
    )

    # The DINOv3 v1 architecture selects RTDETRv2.
    assert target_args.decoder_name == "rtdetrv2"
    target_task_model = target_train_model.get_task_model()
    assert isinstance(target_task_model.decoder, RTDETRTransformerv2)

    # State dict loads cleanly into the reconstructed architecture.
    incompatible = target_train_model.load_train_state_dict(checkpoint_state_dict)
    assert incompatible.missing_keys == []
    assert incompatible.unexpected_keys == []

    # Decoder weights actually landed on the target.
    loaded_decoder_tensor = target_train_model.state_dict()[decoder_keys[0]]
    torch.testing.assert_close(loaded_decoder_tensor, source_decoder_tensor)


@pytest.mark.parametrize(
    ("model_name", "decoder_name", "expected_config_type"),
    [
        ("dinov3/vitt16-notpretrained-ltdetr", None, RTDETRTransformerv2Config),
        ("dinov3/vitt16-notpretrained-ltdetr", "dfine", DFINETransformerConfig),
        ("ltdetrv2-s", None, DFINETransformerConfig),
        ("ltdetrv2-s", "rtdetrv2", RTDETRTransformerv2Config),
    ],
)
def test_resolve_transformer_config__selects_decoder_family(
    model_name: str,
    decoder_name: Literal["rtdetrv2", "dfine"] | None,
    expected_config_type: type[RTDETRTransformerv2Config | DFINETransformerConfig],
) -> None:
    config = LTDETR_MODEL_REGISTRY.get(alias=model_name)()

    transformer_config = _resolve_transformer_config(
        config=config, decoder_name=decoder_name
    )

    assert isinstance(transformer_config, expected_config_type)


@pytest.mark.parametrize(
    ("notpretrained_alias", "pretrained_alias", "expected_backbone_name"),
    [
        # DINOv3 ConvNeXt sizes: previously had no "-notpretrained-ltdetr" alias at
        # all. See https://github.com/lightly-ai/lightly-train/issues/933.
        (
            "dinov3/convnext-tiny-notpretrained-ltdetr",
            "dinov3/convnext-tiny-ltdetr",
            "dinov3/convnext-tiny-notpretrained",
        ),
        (
            "dinov3/convnext-small-notpretrained-ltdetr",
            "dinov3/convnext-small-ltdetr",
            "dinov3/convnext-small-notpretrained",
        ),
        (
            "dinov3/convnext-base-notpretrained-ltdetr",
            "dinov3/convnext-base-ltdetr",
            "dinov3/convnext-base-notpretrained",
        ),
        (
            "dinov3/convnext-large-notpretrained-ltdetr",
            "dinov3/convnext-large-ltdetr",
            "dinov3/convnext-large-notpretrained",
        ),
        # DINOv3 ViT-tiny: alias existed but was broken, pointing to the same class
        # as the pretrained alias (silently still loaded pretrained weights).
        (
            "dinov3/vitt16-notpretrained-ltdetr",
            "dinov3/vitt16-ltdetr",
            "dinov3/vitt16-notpretrained",
        ),
        # DINOv3 ViT-tiny+/small/base/large: previously had no alias at all.
        (
            "dinov3/vitt16plus-notpretrained-ltdetr",
            "dinov3/vitt16plus-ltdetr",
            "dinov3/vitt16plus-notpretrained",
        ),
        (
            "dinov3/vits16-notpretrained-ltdetr",
            "dinov3/vits16-ltdetr",
            "dinov3/vits16-notpretrained",
        ),
        (
            "dinov3/vitb16-notpretrained-ltdetr",
            "dinov3/vitb16-ltdetr",
            "dinov3/vitb16-notpretrained",
        ),
        (
            "dinov3/vitl16-notpretrained-ltdetr",
            "dinov3/vitl16-ltdetr",
            "dinov3/vitl16-notpretrained",
        ),
        # Bonus fix: DINOv2 legacy no-registers variant, requested in the issue.
        (
            "dinov2/vits14-noreg-notpretrained-ltdetr",
            "dinov2/vits14-noreg-ltdetr",
            "dinov2/vits14-noreg-notpretrained",
        ),
    ],
)
def test_notpretrained_ltdetr_alias__resolves_to_distinct_backbone(
    notpretrained_alias: str,
    pretrained_alias: str,
    expected_backbone_name: str,
) -> None:
    # Regression test for https://github.com/lightly-ai/lightly-train/issues/933:
    # a "-notpretrained-ltdetr" alias must resolve to its own config class (not the
    # pretrained class) and that class must point at a backbone entry with no
    # pretrained weights.
    notpretrained_cls = LTDETR_MODEL_REGISTRY.get(alias=notpretrained_alias)
    pretrained_cls = LTDETR_MODEL_REGISTRY.get(alias=pretrained_alias)

    assert notpretrained_cls is not pretrained_cls

    notpretrained_config = notpretrained_cls()
    assert notpretrained_config.backbone_name == expected_backbone_name
    assert notpretrained_config.backbone_name != pretrained_cls().backbone_name

    package_name, backbone_name = notpretrained_config.backbone_name.split("/", 1)
    if package_name == "dinov3":
        assert DINOV3_MODEL_NAME_TO_INFO[backbone_name]["default_weights"] is None
    elif package_name == "dinov2":
        assert DINOV2_MODELS[backbone_name]["url"] == ""


@pytest.mark.parametrize(
    ("eupe_alias", "plain_alias", "expected_backbone_name"),
    [
        # Regression for https://github.com/lightly-ai/lightly-train/issues/980:
        # "-eupe-ltdetr" aliases were registered on the plain config class, so they
        # silently loaded non-EUPE weights despite the name (and docs) promising EUPE.
        (
            "dinov3/convnext-tiny-eupe-ltdetr",
            "dinov3/convnext-tiny-ltdetr",
            "dinov3/convnext-tiny-eupe",
        ),
        (
            "dinov3/convnext-small-eupe-ltdetr",
            "dinov3/convnext-small-ltdetr",
            "dinov3/convnext-small-eupe",
        ),
        (
            "dinov3/convnext-base-eupe-ltdetr",
            "dinov3/convnext-base-ltdetr",
            "dinov3/convnext-base-eupe",
        ),
        (
            "dinov3/vitt16-eupe-ltdetr",
            "dinov3/vitt16-ltdetr",
            "dinov3/vitt16-eupe",
        ),
        (
            "dinov3/vits16-eupe-ltdetr",
            "dinov3/vits16-ltdetr",
            "dinov3/vits16-eupe",
        ),
        (
            "dinov3/vitb16-eupe-ltdetr",
            "dinov3/vitb16-ltdetr",
            "dinov3/vitb16-eupe",
        ),
    ],
)
def test_eupe_ltdetr_alias__resolves_to_distinct_backbone(
    eupe_alias: str,
    plain_alias: str,
    expected_backbone_name: str,
) -> None:
    eupe_cls = LTDETR_MODEL_REGISTRY.get(alias=eupe_alias)
    plain_cls = LTDETR_MODEL_REGISTRY.get(alias=plain_alias)

    assert eupe_cls is not plain_cls

    eupe_config = eupe_cls()
    assert eupe_config.backbone_name == expected_backbone_name
    assert eupe_config.backbone_name != plain_cls().backbone_name

    package_name, backbone_name = eupe_config.backbone_name.split("/", 1)
    assert package_name == "dinov3"
    assert backbone_name in DINOV3_MODEL_NAME_TO_INFO
    assert backbone_name.endswith("-eupe")


@pytest.mark.parametrize(
    ("model_name", "train_args_cls", "expected_decoder_name"),
    [
        (
            "dinov2/vits14-noreg-ltdetr-coco",
            DINOv2LTDETRObjectDetectionTrainArgsV2,
            "rtdetrv2",
        ),
        (
            "dinov2/vits14-noreg-ltdetr",
            DINOv2LTDETRObjectDetectionTrainArgsV2,
            "rtdetrv2",
        ),
        ("dinov3/vitt16-ltdetr", LTDETRObjectDetectionTrainArgs, "rtdetrv2"),
        ("ltdetrv2-s", LTDETRObjectDetectionTrainArgs, "dfine"),
    ],
)
def test_resolve_auto__uses_architecture_decoder(
    model_name: str,
    train_args_cls: type[
        LTDETRObjectDetectionTrainArgs | DINOv2LTDETRObjectDetectionTrainArgsV2
    ],
    expected_decoder_name: Literal["rtdetrv2", "dfine"],
    dummy_yolo_detection_data_args: YOLOObjectDetectionDataArgs,
) -> None:
    model_args = train_args_cls()

    model_args.resolve_auto(
        total_steps=1000,
        gradient_accumulation_steps=1,
        num_batches_per_epoch_per_device=100,
        model_name=model_name,
        model_init_args={},
        data_args=dummy_yolo_detection_data_args,
    )

    assert model_args.decoder_name == expected_decoder_name


def test_resolve_auto__checkpoint_decoder_overrides_architecture(
    dummy_yolo_detection_data_args: YOLOObjectDetectionDataArgs,
) -> None:
    model_args = LTDETRObjectDetectionTrainArgs()

    model_args.resolve_auto(
        total_steps=1000,
        gradient_accumulation_steps=1,
        num_batches_per_epoch_per_device=100,
        model_name="dinov3/vitt16-notpretrained-ltdetr",
        model_init_args={"decoder_name": "dfine"},
        data_args=dummy_yolo_detection_data_args,
    )

    assert model_args.decoder_name == "dfine"


def test_resolve_auto__warns_on_explicit_checkpoint_decoder_conflict(
    caplog: pytest.LogCaptureFixture,
    dummy_yolo_detection_data_args: YOLOObjectDetectionDataArgs,
) -> None:
    model_args = LTDETRObjectDetectionTrainArgs(decoder_name="dfine")

    with caplog.at_level(
        logging.WARNING,
        logger="lightly_train._task_models.dinov3_ltdetr_object_detection.train_model",
    ):
        model_args.resolve_auto(
            total_steps=1000,
            gradient_accumulation_steps=1,
            num_batches_per_epoch_per_device=100,
            model_name="dinov3/vitt16-ltdetr-coco",
            model_init_args={"decoder_name": "rtdetrv2"},
            data_args=dummy_yolo_detection_data_args,
        )

    assert model_args.decoder_name == "dfine"
    assert "checkpoint's decoder_name='rtdetrv2'" in caplog.text


def test_resolve_auto__auto_lr_warmup_steps_short_run(
    dummy_yolo_detection_data_args: YOLOObjectDetectionDataArgs,
) -> None:
    # ``lr_warmup_steps`` defaults to ``"auto"`` so short default runs do not
    # collapse the flat-cosine phase to zero (see P2 Codex review on PR #798).
    model_args = LTDETRObjectDetectionTrainArgs()

    model_args.resolve_auto(
        total_steps=100,
        gradient_accumulation_steps=1,
        num_batches_per_epoch_per_device=100,
        model_name="ltdetrv2-s",
        model_init_args={},
        data_args=dummy_yolo_detection_data_args,
    )

    assert isinstance(model_args.lr_warmup_steps, int)
    assert 0 <= model_args.lr_warmup_steps < 100


def test_task_model_uses_default_image_normalize_when_none() -> None:
    model = LTDETRObjectDetection(
        model_name="dinov3/vitt16-notpretrained-ltdetr",
        classes={0: "class_0", 1: "class_1"},
        image_size=(640, 640),
        image_normalize=None,
        load_weights=False,
    )

    assert model.image_normalize == LTDETR_DEFAULT_IMAGE_NORMALIZE
    assert model.init_args["image_normalize"] is None


def test_task_model_explicit_image_normalize_overrides_default() -> None:
    image_normalize: dict[str, tuple[float, ...]] = {
        "mean": (0.5, 0.5, 0.5),
        "std": (0.25, 0.25, 0.25),
    }

    model = LTDETRObjectDetection(
        model_name="dinov3/vitt16-notpretrained-ltdetr",
        classes={0: "class_0", 1: "class_1"},
        image_size=(640, 640),
        image_normalize=image_normalize,
        load_weights=False,
    )

    assert model.image_normalize == image_normalize


def test_task_model_init_args_roundtrip_preserves_patch_size() -> None:
    model = LTDETRObjectDetection(
        model_name="dinov3/vitt16-notpretrained-ltdetr",
        classes={0: "class_0", 1: "class_1"},
        image_size=(640, 640),
        patch_size=14,
        image_normalize=None,
        backbone_freeze=False,
        backbone_weights=None,
        backbone_args=None,
        load_weights=False,
    )

    assert model.init_args["patch_size"] == 14

    roundtrip_model = LTDETRObjectDetection(
        **model.init_args,
        load_weights=False,
    )
    assert roundtrip_model.init_args == model.init_args
    assert roundtrip_model.init_args["patch_size"] == 14


def test_dinov2_vits14_ltdetr__constructs_and_runs_forward() -> None:
    """dinov2/*-ltdetr uses its own separately-vendored ViT class (DINOv2, not
    DINOv3) and must be wrapped accordingly; regression test for a backbone-wrapper
    dispatch bug where the isinstance/wrapper-selection logic only recognized the
    DINOv3-vendored ViT class.
    """
    model = LTDETRObjectDetection(
        model_name="dinov2/vits14-ltdetr",
        classes={0: "class_0", 1: "class_1"},
        image_size=(224, 224),
        image_normalize=None,
        backbone_freeze=False,
        backbone_weights=None,
        backbone_args=None,
        load_weights=False,
    )
    assert isinstance(model.backbone, DINOSTAs)
    assert model.init_args["patch_size"] is None

    model.eval()
    model.deploy()
    with torch.no_grad():
        output = model(torch.randn(1, 3, 224, 224))
    assert output.logits.shape == (1, 300, 2)
    assert output.boxes.shape == (1, 300, 4)


@pytest.mark.parametrize("decoder_name", ["rtdetrv2", "dfine"])
def test_forward__autocast_unsupported_device(
    decoder_name: Literal["rtdetrv2", "dfine"], mocker: MockerFixture
) -> None:
    model = LTDETRObjectDetection(
        model_name="dinov3/vitt16-notpretrained-ltdetr",
        classes={0: "class_0", 1: "class_1"},
        image_size=(256, 256),
        decoder_name=decoder_name,
        load_weights=False,
    )
    model.eval()
    model.deploy()
    # torch<2.5 raises for e.g. MPS even with enabled=False.
    error = RuntimeError("User specified an unsupported autocast device_type")
    mocker.patch("torch.autocast", side_effect=error)
    mocker.patch("torch.amp.autocast", side_effect=error)

    with torch.no_grad():
        output = model(torch.zeros(1, 3, 256, 256))

    assert output.boxes.shape == (1, 300, 4)


@pytest.mark.parametrize(
    ("patch_size", "expected_image_size"),
    [
        (14, (644, 644)),
        (16, (640, 640)),
        (24, (672, 672)),
        (64, (640, 640)),
    ],
)
def test_train_transform_args__resolve_auto__image_size_is_2x_patch_size_compatible(
    patch_size: int,
    expected_image_size: tuple[int, int],
) -> None:
    train_transform_args = LTDETRObjectDetectionTrainTransformArgs()
    train_transform_args.resolve_auto(model_init_args={"patch_size": patch_size})

    assert train_transform_args.image_size == expected_image_size


@pytest.mark.parametrize("patch_size", [14, 16, 64])
def test_train_transform_args__resolve_auto__scale_jitter_divisible_by_patch_size(
    patch_size: int,
) -> None:
    train_transform_args = LTDETRObjectDetectionTrainTransformArgs()
    train_transform_args.resolve_auto(model_init_args={"patch_size": patch_size})

    assert train_transform_args.scale_jitter is not None, (
        "scale_jitter should not be None after resolve_auto"
    )

    assert train_transform_args.scale_jitter.divisible_by == patch_size * 2


@pytest.mark.parametrize(
    ("patch_size", "expected_image_size"),
    [
        (14, (644, 644)),
        (16, (640, 640)),
        (24, (672, 672)),
        (64, (640, 640)),
    ],
)
def test_val_transform_args__resolve_auto__image_size_is_2x_patch_size_compatible(
    patch_size: int,
    expected_image_size: tuple[int, int],
) -> None:
    val_transform_args = LTDETRObjectDetectionValTransformArgs()
    val_transform_args.resolve_auto(model_init_args={"patch_size": patch_size})

    assert val_transform_args.image_size == expected_image_size


@pytest.mark.parametrize(
    "transform_args_cls",
    [
        LTDETRObjectDetectionTrainTransformArgs,
        LTDETRObjectDetectionValTransformArgs,
    ],
)
def test_transform_args__resolve_auto__preserves_explicit_image_size(
    transform_args_cls: type[
        LTDETRObjectDetectionTrainTransformArgs | LTDETRObjectDetectionValTransformArgs
    ],
) -> None:
    transform_args = transform_args_cls()
    transform_args.resolve_auto(
        model_init_args={"patch_size": 14, "image_size": (672, 672)}
    )

    assert transform_args.image_size == (672, 672)


@pytest.mark.parametrize(
    "transform_args_cls",
    [
        LTDETRObjectDetectionTrainTransformArgs,
        LTDETRObjectDetectionValTransformArgs,
    ],
)
def test_transform_args__resolve_auto__rejects_incompatible_explicit_image_size(
    transform_args_cls: type[
        LTDETRObjectDetectionTrainTransformArgs | LTDETRObjectDetectionValTransformArgs
    ],
) -> None:
    transform_args = transform_args_cls()

    with pytest.raises(ValueError, match=r"2 \* the patch size"):
        transform_args.resolve_auto(
            model_init_args={"patch_size": 14, "image_size": (658, 658)}
        )


@pytest.mark.parametrize(
    ("scheduler_name", "scheduler_cls"),
    [
        ("linear", LinearLR),
        ("flat-cosine", FlatCosineLRScheduler),
    ],
)
def test_get_optimizer__scheduler_modes(
    scheduler_name: Literal["linear", "flat-cosine"],
    scheduler_cls: type[LinearLR] | type[FlatCosineLRScheduler],
) -> None:
    train_model = _create_train_model(
        LTDETRObjectDetectionTrainArgs(
            scheduler_name=scheduler_name,
            lr_warmup_steps=500,
            scheduler_flat_steps=550,
            scheduler_no_aug_steps=150,
        )
    )
    optimizer, scheduler = train_model.get_optimizer(
        total_steps=1000,
        effective_global_batch_size=16,
    )

    assert isinstance(scheduler, scheduler_cls)
    optimizer.step()
    scheduler.step()
    assert len(scheduler.get_last_lr()) == len(optimizer.param_groups)
    scheduler.load_state_dict(scheduler.state_dict())  # type: ignore[no-untyped-call]


def test_get_optimizer__linear_without_warmup() -> None:
    train_model = _create_train_model(
        LTDETRObjectDetectionTrainArgs(
            scheduler_name="linear",
            lr_warmup_steps=0,
        )
    )
    optimizer, scheduler = train_model.get_optimizer(
        total_steps=1000,
        effective_global_batch_size=16,
    )

    for _ in range(3):
        for group in optimizer.param_groups:
            assert group["lr"] == pytest.approx(group["initial_lr"])
        optimizer.step()
        scheduler.step()


def test_get_optimizer__flat_cosine_raises_when_cosine_phase_collapses() -> None:
    train_model = _create_train_model(
        LTDETRObjectDetectionTrainArgs(
            scheduler_name="flat-cosine",
            lr_warmup_steps=1000,
        )
    )

    with pytest.raises(ValueError, match="non-empty cosine phase"):
        train_model.get_optimizer(total_steps=1000, effective_global_batch_size=16)


def test_get_optimizer__linear_warns_when_warmup_exceeds_training(
    caplog: pytest.LogCaptureFixture,
) -> None:
    train_model = _create_train_model(
        LTDETRObjectDetectionTrainArgs(
            scheduler_name="linear",
            lr_warmup_steps=1001,
        )
    )

    with caplog.at_level(
        logging.WARNING,
        logger="lightly_train._task_models.dinov3_ltdetr_object_detection.train_model",
    ):
        train_model.get_optimizer(total_steps=1000, effective_global_batch_size=16)

    assert "the schedule will not complete as intended" in caplog.text


@pytest.mark.parametrize(
    ("patch_size", "feat_strides", "num_levels"),
    [
        (16, [8, 16, 32, 64], 4),
        (14, [7, 14, 28, 56], 4),
        (64, [32, 64, 128, 256], 4),
        (16, [8, 16, 32], 3),
        (14, [7, 14, 28], 3),
        (64, [32, 64, 128], 3),
    ],
)
def test_rtdetr_transformer_v2_config__resolve_auto__patch_size(
    patch_size: int, feat_strides: list[int], num_levels: int
) -> None:
    config = RTDETRTransformerv2Config(
        feat_channels=[-1] * num_levels,
        feat_strides="auto",
        hidden_dim=256,
        num_levels=num_levels,
        num_layers=6,
        num_queries=300,
        num_points=[4] * num_levels,
        dim_feedforward=1024,
    )

    config.resolve_auto(patch_size=patch_size)


def test_predict_batch__composes_stages_in_order(mocker: MockerFixture) -> None:
    model = LTDETRObjectDetection(
        model_name="dinov3/vitt16-notpretrained-ltdetr",
        classes={0: "class_0", 1: "class_1"},
        image_size=(256, 256),
        load_weights=False,
    )

    preprocess_image_spy = mocker.spy(model.preprocessor, "preprocess_image")
    preprocess_batch_spy = mocker.spy(model.preprocessor, "preprocess_batch")
    forward_spy = mocker.spy(model, "forward")
    postprocess_batch_spy = mocker.spy(model.postprocessor, "postprocess_batch")
    postprocess_image_spy = mocker.spy(model.postprocessor, "postprocess_image")
    postprocess_spy = mocker.spy(model.postprocessor, "postprocess")

    images = [torch.rand(3, 480, 640), torch.rand(3, 720, 1280)]
    result = model.predict_batch(images=images)

    assert preprocess_image_spy.call_count == 2

    # The stacked batch is preprocessed in a single call with shape (B, C, H, W).
    assert preprocess_batch_spy.call_count == 1
    (batch_in,) = preprocess_batch_spy.call_args.args
    assert batch_in.shape == (2, 3, 256, 256)

    # forward receives the dense preprocessed batch.
    assert forward_spy.call_count == 1
    (forward_in,) = forward_spy.call_args.args
    assert forward_in.shape == (2, 3, 256, 256)

    # postprocess receives forward's output and one metadata entry per image.
    assert postprocess_spy.call_count == 1
    call = postprocess_spy.call_args.kwargs
    assert call["raw"] is forward_spy.spy_return
    assert call["metadata"] == [
        ObjectDetectionMetadata(orig_h=480, orig_w=640),
        ObjectDetectionMetadata(orig_h=720, orig_w=1280),
    ]

    # Postprocessing mirrors preprocessing: one dense pass over the batch, then one
    # host-side pass per image.
    assert postprocess_batch_spy.call_count == 1
    assert postprocess_image_spy.call_count == 2

    # predict_batch returns whatever the standalone postprocessor produced.
    assert result is postprocess_spy.spy_return


def test_postprocess__accepts_typed_and_mapping_outputs(
    mocker: MockerFixture,
) -> None:
    model = LTDETRObjectDetection(
        model_name="dinov3/vitt16-notpretrained-ltdetr",
        classes={0: "class_0"},
        image_size=(256, 256),
        load_weights=False,
    )
    postprocess = mocker.patch.object(
        model.postprocessor, "postprocess", return_value=[]
    )
    logits = torch.rand(1, 2, 1)
    boxes = torch.rand(1, 2, 4)
    metadata = [ObjectDetectionMetadata(orig_h=480, orig_w=640)]

    typed_raw = ObjectDetectionBatchOutput(logits=logits, boxes=boxes)
    model.postprocess(typed_raw, metadata, threshold=0.5)
    call = postprocess.call_args.kwargs
    assert call["raw"] is typed_raw
    assert call["metadata"] == metadata
    assert call["threshold"] == 0.5

    model.postprocess(
        {"pred_logits": logits, "pred_boxes": boxes}, metadata, threshold=0.25
    )
    call = postprocess.call_args.kwargs
    raw = call["raw"]
    assert isinstance(raw, ObjectDetectionBatchOutput)
    assert raw.logits is logits
    assert raw.boxes is boxes
    assert call["metadata"] == metadata
    assert call["threshold"] == 0.25


def test_predict_sahi_batch__splits_raw_outputs_per_image(
    mocker: MockerFixture,
) -> None:
    model = LTDETRObjectDetection(
        model_name="dinov3/vitt16-notpretrained-ltdetr",
        classes={3: "class_3", 5: "class_5"},
        image_size=(64, 64),
        load_weights=False,
    )
    model._deployed = True
    num_queries = model.num_top_queries

    # With overlap=0.0 the 64x64 image yields one tile (2 rows: global + tile) and the
    # 64x128 image yields two tiles (3 rows). Every row carries exactly one
    # high-confidence detection, made distinguishable by class column, score, and box
    # location, so a wrong start/end slice lands a box in the wrong image.
    rows = [
        (0, 10.0, [0.25, 0.25, 0.25, 0.25]),  # image 0, global
        (1, 9.0, [0.75, 0.75, 0.25, 0.25]),  # image 0, tile (0, 0)
        (1, 8.0, [0.25, 0.25, 0.25, 0.25]),  # image 1, global
        (0, 7.0, [0.75, 0.75, 0.25, 0.25]),  # image 1, tile (0, 0)
        (1, 6.0, [0.25, 0.25, 0.25, 0.25]),  # image 1, tile (64, 0)
    ]
    logits = torch.full((len(rows), num_queries, 2), -10.0)
    boxes = torch.zeros(len(rows), num_queries, 4)
    for row, (class_index, logit, box) in enumerate(rows):
        logits[row, 0, class_index] = logit
        boxes[row, 0] = torch.tensor(box)

    forward = mocker.patch.object(
        model,
        "forward",
        return_value=ObjectDetectionBatchOutput(logits=logits, boxes=boxes),
    )
    postprocess_batch_spy = mocker.spy(model.postprocessor, "postprocess_batch")
    postprocess_image_spy = mocker.spy(model.postprocessor, "postprocess_image")

    output = model.predict_sahi_batch(
        [torch.zeros(3, 64, 64), torch.zeros(3, 64, 128)],
        threshold=0.6,
        overlap=0.0,
    )

    # All tiles of all images go through the model in a single forward pass.
    assert forward.call_args.args[0].shape == (5, 3, 64, 64)

    # The rows of all images are decoded together, then each image is finalized from
    # exactly its own rows.
    assert postprocess_batch_spy.call_count == 1
    decoded = postprocess_batch_spy.spy_return
    assert postprocess_image_spy.call_count == 2
    for index, (start, end) in enumerate([(0, 2), (2, 5)]):
        rows_in = postprocess_image_spy.call_args_list[index].args[0]
        torch.testing.assert_close(rows_in.bboxes, decoded.bboxes[start:end])
        torch.testing.assert_close(rows_in.scores, decoded.scores[start:end])

    # Boxes are in original-image coordinates: global boxes scale by the original
    # size, tile boxes by the tile size plus the tile offset.
    assert len(output) == 2
    torch.testing.assert_close(output[0].labels, torch.tensor([3, 5]))
    torch.testing.assert_close(
        output[0].bboxes,
        torch.tensor([[8.0, 8.0, 24.0, 24.0], [40.0, 40.0, 56.0, 56.0]]),
    )
    torch.testing.assert_close(output[0].scores, torch.tensor([10.0, 9.0]).sigmoid())
    torch.testing.assert_close(output[1].labels, torch.tensor([5, 3, 5]))
    torch.testing.assert_close(
        output[1].bboxes,
        torch.tensor(
            [
                [16.0, 8.0, 48.0, 24.0],
                [40.0, 40.0, 56.0, 56.0],
                [72.0, 8.0, 88.0, 24.0],
            ]
        ),
    )
    torch.testing.assert_close(
        output[1].scores, torch.tensor([8.0, 7.0, 6.0]).sigmoid()
    )


def test_predict__matches_predict_batch(mocker: MockerFixture) -> None:
    model = LTDETRObjectDetection(
        model_name="dinov3/vitt16-notpretrained-ltdetr",
        classes={0: "class_0", 1: "class_1"},
        image_size=(64, 64),
        load_weights=False,
    )
    model._deployed = True
    num_queries = model.num_top_queries
    logits = torch.full((1, num_queries, 2), -10.0)
    logits[0, 0, 1] = 10.0
    boxes = torch.zeros(1, num_queries, 4)
    boxes[0, 0] = torch.tensor([0.5, 0.5, 0.25, 0.25])
    mocker.patch.object(
        model,
        "forward",
        return_value=ObjectDetectionBatchOutput(logits=logits, boxes=boxes),
    )
    image = torch.zeros(3, 64, 128)

    single = model.predict(image)
    batched = model.predict_batch([image])[0]

    torch.testing.assert_close(single.labels, batched.labels)
    torch.testing.assert_close(single.bboxes, batched.bboxes)
    torch.testing.assert_close(single.scores, batched.scores)


def test_predict_batch__rejects_empty_input() -> None:
    model = LTDETRObjectDetection(
        model_name="dinov3/vitt16-notpretrained-ltdetr",
        classes={0: "class_0", 1: "class_1"},
        image_size=(64, 64),
        load_weights=False,
    )
    with pytest.raises(ValueError, match="at least one image"):
        model.predict_batch([])


def test_predict_sahi_batch__rejects_empty_input() -> None:
    model = LTDETRObjectDetection(
        model_name="dinov3/vitt16-notpretrained-ltdetr",
        classes={0: "class_0", 1: "class_1"},
        image_size=(64, 64),
        load_weights=False,
    )
    with pytest.raises(ValueError, match="at least one image"):
        model.predict_sahi_batch([])


@pytest.mark.requires("onnx", "onnxruntime")
def test_export_onnx__dynamic_batch_size(tmp_path: Path) -> None:
    import numpy as np
    import onnx
    import onnxruntime as ort

    model = LTDETRObjectDetection(
        model_name="dinov3/vitt16-notpretrained-ltdetr",
        classes={0: "car", 1: "person"},
        image_size=(256, 256),
        load_weights=False,
    )

    out = tmp_path / "model.onnx"
    model.export_onnx(out=out, simplify=False, verify=True)

    onnx_model = onnx.load(out)
    input_batch_dim = onnx_model.graph.input[0].type.tensor_type.shape.dim[0]
    assert input_batch_dim.dim_param == "batch_size"

    import torch

    inputs = np.random.randn(3, 3, 256, 256).astype(np.float32)

    session = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    onnx_outputs = session.run(None, {"images": inputs})

    with torch.no_grad():
        torch_outputs = model(torch.from_numpy(inputs))

    # Compare via the shared helper, which accounts for query ordering differences.
    assert_onnx_outputs_close(onnx_outputs, torch_outputs)


@pytest.mark.requires("onnx", "onnxruntime")
def test_export_onnx__checks(tmp_path: Path) -> None:
    # The graph must pass the full ONNX checker, which requires the dynamo
    # shape-annotation repair. It must also not contain a GridSample op: TensorRT
    # converts it incorrectly for the deformable-attention sampling, so deployment
    # swaps it for a gather-based bilinear equivalent.
    import onnx

    model = LTDETRObjectDetection(
        model_name="ltdetrv2-s",
        classes={0: "car", 1: "person"},
        image_size=(256, 256),
        load_weights=False,
    )

    out = tmp_path / "model.onnx"
    # verify=True runs onnx.checker(full_check=True) and a numerical ORT comparison.
    model.export_onnx(out=out, simplify=True, verify=True)

    onnx.checker.check_model(str(out), full_check=True)

    onnx_model = onnx.load(out)
    op_types = {node.op_type for node in onnx_model.graph.node}
    assert "GridSample" not in op_types


@pytest.mark.requires("onnx", "onnxruntime")
def test_export_onnx__static_batch_size(tmp_path: Path) -> None:
    model = LTDETRObjectDetection(
        model_name="dinov3/vitt16-notpretrained-ltdetr",
        classes={0: "car", 1: "person"},
        image_size=(256, 256),
        load_weights=False,
    )

    out = tmp_path / "model.onnx"
    model.export_onnx(
        out=out, batch_size=3, dynamic_batch_size=False, simplify=False, verify=True
    )


def test_export_onnx__rejects_shape_overrides(tmp_path: Path) -> None:
    model = LTDETRObjectDetection(
        model_name="dinov3/vitt16-notpretrained-ltdetr",
        classes={0: "car", 1: "person"},
        image_size=(256, 256),
        load_weights=False,
    )

    with pytest.raises(
        ValueError,
        match="shape_overrides is not supported for LT-DETR object detection.",
    ):
        model.export_onnx(
            out=tmp_path / "model.onnx",
            shape_overrides={"images": (3, None, None)},
        )


@pytest.mark.requires("openvino", TORCH_DIM_HINTS_AVAILABLE)
@pytest.mark.parametrize(
    "model_name, precision, dynamic_batch_size",
    [
        ("dinov3/vitt16-notpretrained-ltdetr", "fp32", True),
        ("dinov3/vitt16-notpretrained-ltdetr", "fp32", False),
        ("dinov3/vitt16-notpretrained-ltdetr", "fp16", True),
        ("ltdetrv2-s", "fp32", True),
    ],
)
# run=False because the crash kills the pytest process.
@pytest.mark.xfail(
    sys.platform.startswith("win"),
    reason="OpenVINO crashes with an illegal instruction on some CPUs.",
    run=False,
)
def test_export_openvino(
    tmp_path: Path,
    model_name: str,
    precision: Literal["fp32", "fp16"],
    dynamic_batch_size: bool,
) -> None:
    import openvino as ov

    model = LTDETRObjectDetection(
        model_name=model_name,
        classes={0: "car", 1: "person"},
        image_size=(256, 256),
        load_weights=False,
    )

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
    assert outputs["logits"].shape[0] == batch_size
    assert outputs["logits"].shape[2] == 2
    assert outputs["boxes"].shape == (*outputs["logits"].shape[:2], 4)


@pytest.mark.requires("coremltools", TORCH_DIM_HINTS_AVAILABLE)
@pytest.mark.parametrize(
    "precision",
    [
        "fp32",
        "fp16",
        pytest.param(
            "int8",
            marks=pytest.mark.skipif(
                sys.platform != "darwin", reason="Int8 calibration requires macOS."
            ),
        ),
    ],
)
def test_export_coreml(
    tmp_path: Path, precision: Literal["fp32", "fp16", "int8"]
) -> None:
    import coremltools as ct

    helpers.create_images(tmp_path / "images", files=2, height=64, width=64)
    model = LTDETRObjectDetection(
        model_name="ltdetrv2-s",
        image_size=(256, 256),
        classes={0: "car", 1: "person"},
        load_weights=False,
    )
    out = tmp_path / "model.mlpackage"
    # verify=True compares the outputs to the PyTorch model on macOS.
    model.export_coreml(
        out=out,
        precision=precision,
        calibration_data=tmp_path / "images" if precision == "int8" else None,
        verify=True,
    )

    spec = ct.models.MLModel(str(out), skip_model_load=True).get_spec()
    assert [output.name for output in spec.description.output] == ["logits", "boxes"]


@pytest.mark.requires("openvino", "nncf", TORCH_DIM_HINTS_AVAILABLE)
@pytest.mark.parametrize(
    "model_name",
    [
        "dinov3/convnext-tiny-notpretrained-ltdetr",
        "dinov3/vitt16-notpretrained-ltdetr",
        "ltdetrv2-s",
    ],
)
# run=False because the crash kills the pytest process.
@pytest.mark.xfail(
    sys.platform.startswith("win"),
    reason="OpenVINO crashes with an illegal instruction on some CPUs.",
    run=False,
)
def test_export_openvino__int8(tmp_path: Path, model_name: str) -> None:
    import openvino as ov

    helpers.create_images(tmp_path / "images", files=2, height=64, width=64)
    model = LTDETRObjectDetection(
        model_name=model_name,
        image_size=(256, 256),
        classes={0: "car", 1: "person"},
        load_weights=False,
    )

    out = tmp_path / "model.xml"
    model.export_openvino(
        out=out, precision="int8", calibration_data=tmp_path / "images"
    )

    ov_model = ov.Core().read_model(out)
    op_types = [op.get_type_name() for op in ov_model.get_ops()]
    assert "FakeQuantize" in op_types
    outputs = ov.Core().compile_model(ov_model, "CPU")(
        {"images": torch.rand(1, 3, 256, 256).numpy()}
    )
    assert outputs["logits"].shape[2] == 2
    assert outputs["boxes"].shape == (*outputs["logits"].shape[:2], 4)


@pytest.mark.requires("onnx", "onnxruntime", "onnxslim", TORCH_ONNX_DYNAMO_AVAILABLE)
@pytest.mark.parametrize(
    "model_name",
    [
        "dinov3/convnext-tiny-notpretrained-ltdetr",
        "dinov3/vitt16-notpretrained-ltdetr",
        "ltdetrv2-s",
    ],
)
def test_export_tensorrt__int8(
    tmp_path: Path, mocker: MockerFixture, model_name: str
) -> None:
    """Checks the quantized ONNX model. Building the engine requires TensorRT."""
    import onnx

    export = mocker.patch(
        "lightly_train._export.export_tensorrt.tensorrt_helpers.export_tensorrt"
    )
    helpers.create_images(tmp_path / "images", files=2, height=64, width=64)
    model = LTDETRObjectDetection(
        model_name=model_name,
        image_size=(256, 256),
        classes={0: "car", 1: "person"},
        load_weights=False,
    )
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
@pytest.mark.parametrize("batch_size", [1, 3])
@pytest.mark.parametrize("precision", ["fp32", "fp16"])
def test_export_migraphx(
    tmp_path: Path, batch_size: int, precision: Literal["fp32", "fp16"]
) -> None:
    import migraphx  # type: ignore[import-not-found]
    import numpy as np
    import onnx
    import onnxruntime as ort

    model = LTDETRObjectDetection(
        model_name="dinov3/vitt16-notpretrained-ltdetr",
        classes={0: "car", 1: "person"},
        image_size=(256, 256),
        load_weights=False,
    )

    out = tmp_path / "model.mxr"
    model.export_migraphx(out=out, batch_size=batch_size, precision=precision)

    assert out.is_file()
    assert out.with_suffix(".onnx").is_file()
    onnx_model = onnx.load(out.with_suffix(".onnx"))
    input_shape = onnx_model.graph.input[0].type.tensor_type.shape
    assert [dimension.dim_value for dimension in input_shape.dim] == [
        batch_size,
        3,
        256,
        256,
    ]

    inputs = (
        np.random.default_rng(0)
        .normal(size=(batch_size, 3, 256, 256))
        .astype(np.float32)
    )
    onnx_outputs = ort.InferenceSession(
        str(out.with_suffix(".onnx")), providers=["CPUExecutionProvider"]
    ).run(None, {"images": inputs})
    program = migraphx.load(str(out))
    migraphx_outputs = [
        np.array(output)
        for output in program.run({"images": migraphx.argument(inputs)})
    ]

    assert_onnx_outputs_close(
        migraphx_outputs, [torch.from_numpy(output) for output in onnx_outputs]
    )


@pytest.mark.requires("onnx", "onnxruntime")
@pytest.mark.gpu
@pytest.mark.parametrize("decoder_name", ["rtdetrv2", "dfine"])
def test_export_onnx__fp16(
    tmp_path: Path, decoder_name: Literal["rtdetrv2", "dfine"]
) -> None:
    import onnx

    model = LTDETRObjectDetection(
        model_name="dinov3/vitt16-notpretrained-ltdetr",
        classes={0: "car", 1: "person"},
        image_size=(256, 256),
        load_weights=False,
    )

    out = tmp_path / "model.onnx"
    model.export_onnx(out=out, precision="fp16", simplify=True, verify=True)

    model_onnx = onnx.load(str(out))
    # Verify the model has fp16 tensors.
    has_fp16 = any(
        init.data_type == onnx.TensorProto.FLOAT16
        for init in model_onnx.graph.initializer
    )
    assert has_fp16


class TestLTDETRObjectDetection:
    @pytest.mark.parametrize(
        ("model_name", "precision", "expected_strongly_typed"),
        [
            ("dinov3/vits16-ltdetr", "fp16", True),
            ("dinov3/vits16-notpretrained-ltdetr", "fp16", True),
            ("dinov3/vits16-eupe-ltdetr", "fp16", True),
            ("dinov3/vits16-ltdetr", "fp32", False),
            ("dinov3/vitt16-notpretrained-ltdetr", "fp16", False),
            ("dinov2/vits14-notpretrained-ltdetr", "fp16", False),
        ],
    )
    def test_tensorrt_export_policy__strongly_typed(
        self,
        model_name: str,
        precision: Literal["fp32", "fp16"],
        expected_strongly_typed: bool,
    ) -> None:
        model = LTDETRObjectDetection(
            model_name=model_name,
            classes={0: "car", 1: "person"},
            image_size=(256, 256),
            load_weights=False,
        )

        policy = model.tensorrt_export_policy(precision)

        assert policy.strongly_typed is expected_strongly_typed
        assert policy.fp32_attention_scores is False


# ---------------------------------------------------------------------------
# EdgeCrafter (ECViT) backbone tests
# ---------------------------------------------------------------------------
#
# The ECViT backbones are exposed under the ``edgecrafter/`` package prefix
# (e.g. ``edgecrafter/ecvitt-ltdetr``) and are dispatched inside the DINOv3
# LTDETR task model. These tests verify the wiring without depending on the
# pretrained weight download.


ECVIT_LTDETR_MODEL_NAMES = [
    "edgecrafter/ecvitt-ltdetr",
    "edgecrafter/ecvittplus-ltdetr",
    "edgecrafter/ecvits-ltdetr",
    "edgecrafter/ecvitsplus-ltdetr",
]


@pytest.mark.parametrize("model_name", ECVIT_LTDETR_MODEL_NAMES)
def test_is_supported_model__ecvit(model_name: str) -> None:
    assert LTDETRObjectDetection.is_supported_model(model_name) is True


@pytest.mark.parametrize("model_name", ECVIT_LTDETR_MODEL_NAMES)
def test_parse_model_name__ecvit(model_name: str) -> None:
    parsed = LTDETRObjectDetection.parse_model_name(model_name)
    assert parsed["package_name"] == "edgecrafter"
    assert parsed["model_name"] == model_name
    # backbone_name is the bare ECViT preset (no package prefix, no -ltdetr
    # suffix).
    assert parsed["backbone_name"] in {
        "ecvitt",
        "ecvittplus",
        "ecvits",
        "ecvitsplus",
    }


@pytest.mark.parametrize("model_name", ECVIT_LTDETR_MODEL_NAMES)
def test_create_train_model__ecvit(
    model_name: str,
    dummy_yolo_detection_data_args: YOLOObjectDetectionDataArgs,
) -> None:
    from lightly_train._task_models.ltdetr_components.ecvit_vit_wrapper import (
        ECViTBackboneWrapper,
    )

    model_args = LTDETRObjectDetectionTrainArgs()
    model_args.resolve_auto(
        total_steps=1000,
        gradient_accumulation_steps=1,
        num_batches_per_epoch_per_device=100,
        model_name=model_name,
        model_init_args={},
        data_args=dummy_yolo_detection_data_args,
    )
    # ECViT always resolves to patch_size=16 (the ECViT-NN ConvPyramidPatchEmbed
    # uses a fixed patch size of 16).
    assert model_args.patch_size == 16

    train_model = _create_train_model(
        model_args, model_name=model_name, model_init_args={"patch_size": 16}
    )
    task_model = train_model.model
    # The backbone must be an ECViTBackboneWrapper, not a DINOv3 wrapper.
    assert isinstance(task_model.backbone, ECViTBackboneWrapper)
    # ECViT has no mask_token.
    assert not hasattr(task_model.backbone, "mask_token")
    # The wrapped ECViTModelWrapper itself must not have a mask_token either.
    assert not hasattr(task_model.backbone.backbone_model, "mask_token")


# ---------------------------------------------------------------------------
# Short LT-DETRv2 alias tests
# ---------------------------------------------------------------------------
#
# ``ltdetrv2-{s,m,l,x}`` is a public alias that resolves to the canonical
# EdgeCrafter (ECViT) LT-DETR object-detection model name. These tests verify
# that the alias is accepted by ``is_supported_model`` and resolves to the
# correct canonical name in ``parse_model_name``.

LTDETR_V2_ALIAS_MODEL_NAMES = [
    "ltdetrv2-s",
    "ltdetrv2-m",
    "ltdetrv2-l",
    "ltdetrv2-x",
]

LTDETR_V2_ALIAS_TO_CANONICAL: dict[str, str] = {
    "ltdetrv2-s": "edgecrafter/ecvitt-ltdetr",
    "ltdetrv2-m": "edgecrafter/ecvittplus-ltdetr",
    "ltdetrv2-l": "edgecrafter/ecvits-ltdetr",
    "ltdetrv2-x": "edgecrafter/ecvitsplus-ltdetr",
}


@pytest.mark.parametrize("model_name", LTDETR_V2_ALIAS_MODEL_NAMES)
def test_is_supported_model__ltdetrv2_alias(model_name: str) -> None:
    assert LTDETRObjectDetection.is_supported_model(model_name) is True


@pytest.mark.parametrize(
    ("alias", "canonical"),
    list(LTDETR_V2_ALIAS_TO_CANONICAL.items()),
)
def test_parse_model_name__ltdetrv2_alias(alias: str, canonical: str) -> None:
    parsed = LTDETRObjectDetection.parse_model_name(alias)
    assert parsed["package_name"] == "edgecrafter"
    assert parsed["model_name"] == canonical
    # backbone_name must be the bare ECViT preset (no package prefix, no
    # -ltdetr suffix) so the EdgeCrafter package can load the weights.
    expected_backbone_name = canonical
    if expected_backbone_name.startswith("edgecrafter/"):
        expected_backbone_name = expected_backbone_name[len("edgecrafter/") :]
    if expected_backbone_name.endswith("-ltdetr"):
        expected_backbone_name = expected_backbone_name[: -len("-ltdetr")]
    assert parsed["backbone_name"] == expected_backbone_name


def test_list_model_names__includes_ltdetrv2_aliases() -> None:
    names = LTDETRObjectDetection.list_model_names()
    for alias in LTDETR_V2_ALIAS_MODEL_NAMES:
        assert alias in names, f"Expected alias {alias!r} in list_model_names()"


@pytest.mark.parametrize(
    "model_name",
    [
        "edgecrafter/ecvitt-ltdetr",
        "edgecrafter/ecvittplus-ltdetr",
        "edgecrafter/ecvits-ltdetr",
        "edgecrafter/ecvitsplus-ltdetr",
        "edgecrafter/ecvitt-ltdetr-coco",
        "edgecrafter/ecvittplus-ltdetr-coco",
        "edgecrafter/ecvits-ltdetr-coco",
    ],
)
def test_list_model_names__excludes_legacy_names(model_name: str) -> None:
    assert model_name not in LTDETRObjectDetection.list_model_names()
    # Existing checkpoints store the legacy names.
    assert LTDETRObjectDetection.is_supported_model(model_name)
    assert LTDETRObjectDetection.parse_model_name(model_name)["package_name"] == (
        "edgecrafter"
    )


@pytest.mark.parametrize("should_freeze", [True, False])
def test_freeze_backbone_on_set_train_mode__ecvit(should_freeze: bool) -> None:
    model_args = LTDETRObjectDetectionTrainArgs(
        use_ema_model=True,
        backbone_freeze=should_freeze,
    )
    train_model = _create_train_model(
        model_args,
        model_name="edgecrafter/ecvitt-ltdetr",
        model_init_args={"patch_size": 16},
    )
    task_model_backbone = train_model.model.backbone
    assert isinstance(task_model_backbone, nn.Module)
    assert not hasattr(task_model_backbone, "mask_token")

    train_model.set_train_mode()

    assert _is_module_frozen(task_model_backbone) == should_freeze


def test_resolve_auto__ecvit_patch_size_is_16(
    dummy_yolo_detection_data_args: YOLOObjectDetectionDataArgs,
) -> None:
    # Belt-and-braces: the explicit resolve_auto test for the ECViT package
    # branch, separate from the parametrized _create_train_model test above.
    model_args = LTDETRObjectDetectionTrainArgs()
    model_args.resolve_auto(
        total_steps=1000,
        gradient_accumulation_steps=1,
        num_batches_per_epoch_per_device=100,
        model_name="edgecrafter/ecvitsplus-ltdetr",
        model_init_args={},
        data_args=dummy_yolo_detection_data_args,
    )
    assert model_args.patch_size == 16


def test_resolve_auto__ecvit_model_init_args_patch_size_wins(
    dummy_yolo_detection_data_args: YOLOObjectDetectionDataArgs,
) -> None:
    # An explicit ``patch_size`` in ``model_init_args`` must override the
    # ECViT default of 16 (same precedence as the DINOv3 path).
    model_args = LTDETRObjectDetectionTrainArgs()
    model_args.resolve_auto(
        total_steps=1000,
        gradient_accumulation_steps=1,
        num_batches_per_epoch_per_device=100,
        model_name="edgecrafter/ecvitt-ltdetr",
        model_init_args={"patch_size": 32},
        data_args=dummy_yolo_detection_data_args,
    )
    assert model_args.patch_size == 32


@pytest.mark.parametrize("model_name", ECVIT_LTDETR_MODEL_NAMES)
def test_task_model__ecvit_rejects_non_16_patch_size(model_name: str) -> None:
    # The ECViT-NN ConvPyramidPatchEmbed only supports patch_size=16. The
    # task model must reject any other value with a ValueError naming the
    # constraint; otherwise the decoder's `config.resolve_auto` would build
    # strides at the wrong scale and anchors would be misaligned.
    with pytest.raises(ValueError, match=r"patch_size=16"):
        LTDETRObjectDetection(
            model_name=model_name,
            classes={0: "class_0", 1: "class_1"},
            image_size=(640, 640),
            patch_size=32,
            load_weights=False,
        )


@pytest.mark.parametrize("model_name", ECVIT_LTDETR_MODEL_NAMES)
@pytest.mark.parametrize("patch_size", [16, None])
def test_task_model__ecvit_accepts_patch_size_16_or_default(
    model_name: str, patch_size: int | None
) -> None:
    # Either an explicit patch_size=16 or the default None must construct
    # successfully, and the decoder strides must be `[8, 16, 32]` (matching
    # what the ECViTBackboneWrapper actually emits).
    model = LTDETRObjectDetection(
        model_name=model_name,
        classes={0: "class_0", 1: "class_1"},
        image_size=(640, 640),
        patch_size=patch_size,
        load_weights=False,
    )
    assert model.decoder.feat_strides == [8, 16, 32]


@pytest.mark.parametrize("model_name", ECVIT_LTDETR_MODEL_NAMES)
def test_get_optimizer__ecvit_splits_pretrained_backbone_from_projector(
    model_name: str,
) -> None:
    # The pretrained ECViT VisionTransformer must get the low
    # `backbone_lr_factor`, but the freshly initialized projector must train
    # at the full detector LR. Otherwise the connector never converges
    # during fine-tuning.
    from lightly_train._models.ecvit.ecvit import ECViTModelWrapper
    from lightly_train._task_models.ltdetr_components.ecvit_vit_wrapper import (
        ECViTBackboneWrapper,
    )

    # Pin the linear scheduler here: this test asserts optimizer param-group
    # membership and LRs (the backbone/detector split), not the scheduler.
    # The default `flat-cosine` would otherwise auto-resolve flat/no_aug steps
    # from the test's `total_steps=1000` and collide with the default
    # `lr_warmup_steps=2000`.
    # `scheduler_start_factor=1.0` neutralizes LinearLR's init `step()` scaling.
    train_model = _create_train_model(
        LTDETRObjectDetectionTrainArgs(
            scheduler_name="linear",
            scheduler_start_factor=1.0,
        ),
        model_name=model_name,
        model_init_args={"patch_size": 16},
    )
    backbone = train_model.model.backbone
    assert isinstance(backbone, ECViTBackboneWrapper)
    ecvit_wrapper = backbone.backbone_model
    assert isinstance(ecvit_wrapper, ECViTModelWrapper)

    pretrained_param_ids = {id(p) for p in ecvit_wrapper.backbone.parameters()}
    projector_param_ids = {id(p) for p in ecvit_wrapper.projector.parameters()}
    assert pretrained_param_ids.isdisjoint(projector_param_ids)
    assert len(pretrained_param_ids) > 0
    assert len(projector_param_ids) > 0

    optimizer, _ = train_model.get_optimizer(
        total_steps=1000,
        effective_global_batch_size=train_model.model_args.reference_effective_global_batch_size,
    )
    by_name = {g["name"]: g for g in optimizer.param_groups}

    expected_backbone_lr = (
        train_model.model_args.lr * train_model.model_args.backbone_lr_factor
    )
    expected_detector_lr = train_model.model_args.lr

    # Params get split between the weight-decay and no-weight-decay variants
    # of each LR group based on `optimizer_helpers.get_weight_decay_parameters`.
    # Assert membership on the union of the two variants per side.
    backbone_union_ids: set[int] = set()
    for group_name in ("backbone", "backbone_no_wd"):
        group = by_name[group_name]
        assert group["lr"] == pytest.approx(expected_backbone_lr)
        backbone_union_ids.update(id(p) for p in group["params"])
    assert backbone_union_ids == pretrained_param_ids, (
        "backbone groups together must contain exactly the pretrained "
        "ECViT VisionTransformer params (and nothing else)"
    )

    detector_union_ids: set[int] = set()
    for group_name in ("detector", "detector_no_wd"):
        group = by_name[group_name]
        assert group["lr"] == pytest.approx(expected_detector_lr)
        detector_union_ids.update(id(p) for p in group["params"])
    # The freshly initialized projector must end up in the detector group
    # (not the backbone group) so it trains at the full detector LR.
    assert projector_param_ids <= detector_union_ids, (
        "detector groups together must include the freshly initialized ECViT projector"
    )
    assert projector_param_ids.isdisjoint(backbone_union_ids), (
        "projector params must not be in the backbone groups"
    )


@pytest.mark.parametrize(
    "model_name, expected_transform_cls",
    [
        ("ltdetrv2-m", LTDETRv2ObjectDetectionTrainTransform),
        ("edgecrafter/ecvits-ltdetr", LTDETRv2ObjectDetectionTrainTransform),
        ("dinov3/vits16-ltdetr", LTDETRObjectDetectionTrainTransform),
    ],
)
def test_get_train_transform_cls__scopes_ltdetrv2_defaults(
    model_name: str, expected_transform_cls: type
) -> None:
    assert (
        LTDETRObjectDetectionTrain.get_train_transform_cls(model_name)
        is expected_transform_cls
    )


@pytest.mark.parametrize(
    "model_name, expected_args_cls, expected_backbone_lr_factor",
    [
        ("ltdetrv2-s", LTDETRObjectDetectionTrainArgs, 0.05),
        ("ltdetrv2-m", LTDETRv2ObjectDetectionLargeTrainArgs, 0.0025),
        ("ltdetrv2-l", LTDETRv2ObjectDetectionLargeTrainArgs, 0.0025),
        ("ltdetrv2-x", LTDETRv2ObjectDetectionLargeTrainArgs, 0.0025),
        ("edgecrafter/ecvits-ltdetr", LTDETRv2ObjectDetectionLargeTrainArgs, 0.0025),
        ("dinov3/vits16-ltdetr", LTDETRObjectDetectionTrainArgs, 0.05),
    ],
)
def test_get_train_model_args_cls__scopes_ltdetrv2_large_backbone_lr_factor(
    model_name: str, expected_args_cls: type, expected_backbone_lr_factor: float
) -> None:
    args_cls = LTDETRObjectDetectionTrain.get_train_model_args_cls(model_name)
    assert args_cls is expected_args_cls
    assert args_cls().backbone_lr_factor == expected_backbone_lr_factor


def test_validation_step__visualization_results_are_dicts() -> None:
    train_model = _create_train_model(LTDETRObjectDetectionTrainArgs())
    train_model.eval()
    fabric = Fabric(accelerator="cpu", devices=1)
    batch: ObjectDetectionBatch = {
        "image_path": ["a.jpg"],
        "image": torch.rand(1, 3, *train_model.model.image_size),
        "bboxes": [torch.tensor([[0.5, 0.5, 0.2, 0.2]])],
        "classes": [torch.tensor([1])],
        "original_size": [(640, 480)],
    }

    result = train_model.validation_step(fabric=fabric, batch=batch, step=0)

    assert isinstance(
        result.visualization, object_detection.ObjectDetectionTaskStepVisualization
    )
    assert result.visualization.results is not None
    assert [type(r) for r in result.visualization.results] == [dict]
    assert result.create_prediction_image() is not None
