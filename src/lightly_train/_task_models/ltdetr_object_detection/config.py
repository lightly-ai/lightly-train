#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

from typing import Any, Literal

from pydantic import Field

from lightly_train._configs.config import ConfigsNamespace
from lightly_train._configs.model_registry import (
    DownloadableCheckpoint,
    ModelAlias,
    ModelRegistry,
)
from lightly_train._export.export_tensorrt import TensorRTExportPolicy
from lightly_train._task_models.ltdetr_components.config import (
    DFINETransformerConfig,
    ECViTBackboneWrapperConfig,
    HybridEncoderConfig,
    LTDETRBaseConfig,
    LTDETRConfig,
    LTDETRDFINETransformerConfig,
    LTDETRProjectionEncoderConfig,
    LTDETRRTDETRBackboneWrapperConfig,
    LTDETRRTDETRNoSTABackboneWrapperConfig,
    LTDETRRTDETRTransformerv2Config,
    ProjectionEncoderConfig,
    RTDETRBackboneWrapperConfig,
    RTDETRTransformerv2Config,
)

LTDETR_MODEL_REGISTRY: ModelRegistry[LTDETRConfig] = ModelRegistry()

# COCO-pretrained weights shared by the ltdetrv2-s-coco /
# edgecrafter-ecvitt-ltdetr-coco aliases.
# NOTE: These checkpoints are NOT the lightning ckpt, but rather .pt in exported_model
_ECVITT_COCO_URL = "edgecrafter_ecvitt_ltdetr_coco_260624_f8aefe49.pt"
_ECVITT_COCO_SHA256 = "f8aefe499be1579c55bfcb288f623399ea5f4efef0c5a5f00960663efeda4f49"

_ECVITTPLUS_COCO_URL = "edgecrafter_ecvittplus_ltdetr_coco_260720_723357e9.pt"
_ECVITTPLUS_COCO_SHA256 = (
    "723357e921c77f8041f44875f5edce8645412ccc5d13fb7dca93271d525c1641"
)
_ECVITS_COCO_URL = "edgecrafter_ecvits_ltdetr_coco_260720_62ff87cd.pt"
_ECVITS_COCO_SHA256 = "62ff87cd792c87e00f53da0c62ae91a63927e0ce2088c5cf018edffa513ccb6c"

_DINOV3_VITT16_COCO_URL = "dinov3_vitt16_ltdetr_coco_251218_dfd34210.pt"
_DINOV3_VITT16_COCO_SHA256 = (
    "dfd34210a1a3375793d149a55d9b49e6e8b783458bdd4cd76fd28fa2d61dbb37"
)
_DINOV3_VITT16PLUS_COCO_URL = "dinov3_vitt16plus_ltdetr_coco_251218_af499c82.pt"
_DINOV3_VITT16PLUS_COCO_SHA256 = (
    "af499c825436013098a77a028ff5cf08dbf31118f4d68b15eefa6fdd9635f5d2"
)
_DINOV3_VITS16_COCO_URL = "dinov3_vits16_ltdetr_coco_251218_4812416b.pt"
_DINOV3_VITS16_COCO_SHA256 = (
    "4812416b861a80f305889cf1408775044c8b05f1baf9be45cd4b1d0edd5d4532"
)
_DINOV3_CONVNEXT_TINY_COCO_URL = "dinov3_convnext_tiny_ltdetr_coco_251218_35bbc4fb.pt"
_DINOV3_CONVNEXT_TINY_COCO_SHA256 = (
    "35bbc4fbec3bb9fa113a33f1013abaab1952edf3335f98624b5914812d63d26c"
)
_DINOV3_CONVNEXT_SMALL_COCO_URL = "dinov3_convnext_small_ltdetr_coco_251218_8f7109ab.pt"
_DINOV3_CONVNEXT_SMALL_COCO_SHA256 = (
    "8f7109ab406aa92791e4e4ca6249ab9a863734795676c81b91dbd4cc4b1ef387"
)
_DINOV3_CONVNEXT_BASE_COCO_URL = "dinov3_convnext_base_ltdetr_coco_251218_836adb6b.pt"
_DINOV3_CONVNEXT_BASE_COCO_SHA256 = (
    "836adb6b5122665a24b6da3ee1720b9f3d0fc3c30cee44cfbd98dcb79fe0809a"
)
_DINOV3_CONVNEXT_LARGE_COCO_URL = "dinov3_convnext_large_ltdetr_coco_251218_03fe6750.pt"
_DINOV3_CONVNEXT_LARGE_COCO_SHA256 = (
    "03fe6750392daf3ecd32bbab3f144bd5c4d6cdc8bd75635f9e1c5e296e7dd8b0"
)
_DINOV2_VITS14_NOREG_COCO_URL = "dinov2_vits14_noreg_ltdetr_coco_251218_4e1f523d.pt"
_DINOV2_VITS14_NOREG_COCO_SHA256 = (
    "4e1f523db68c94516ee5b35a91f24267657af474bea58b52a7f7e51ec2d8f717"
)


class LTDETRConfigRegistry(ConfigsNamespace):
    @LTDETR_MODEL_REGISTRY.register(
        ModelAlias(
            name="dinov3/convnext-tiny-ltdetr-coco",
            downloadable_checkpoint=DownloadableCheckpoint(
                url=_DINOV3_CONVNEXT_TINY_COCO_URL,
                sha256=_DINOV3_CONVNEXT_TINY_COCO_SHA256,
            ),
        ),
        "dinov3/convnext-tiny-ltdetr",
    )
    class DINOv3ConvNeXtTiny(LTDETRBaseConfig.CNNTiny):
        version: Literal["v1"] = "v1"
        backbone_name: str = "dinov3/convnext-tiny"
        transformer: RTDETRTransformerv2Config | DFINETransformerConfig = Field(
            default_factory=LTDETRRTDETRTransformerv2Config.CNNTiny
        )
        backbone_args: dict[str, Any] = Field(default_factory=dict)

    @LTDETR_MODEL_REGISTRY.register("dinov3/convnext-tiny-notpretrained-ltdetr")
    class DINOv3ConvNeXtTinyNotPretrained(LTDETRBaseConfig.CNNTiny):
        version: Literal["v1"] = "v1"
        backbone_name: str = "dinov3/convnext-tiny-notpretrained"
        transformer: RTDETRTransformerv2Config | DFINETransformerConfig = Field(
            default_factory=LTDETRRTDETRTransformerv2Config.CNNTiny
        )
        backbone_args: dict[str, Any] = Field(default_factory=dict)

    @LTDETR_MODEL_REGISTRY.register("dinov3/convnext-tiny-eupe-ltdetr")
    class DINOv3ConvNeXtTinyEUPE(LTDETRBaseConfig.CNNTiny):
        version: Literal["v1"] = "v1"
        backbone_name: str = "dinov3/convnext-tiny-eupe"
        transformer: RTDETRTransformerv2Config | DFINETransformerConfig = Field(
            default_factory=LTDETRRTDETRTransformerv2Config.CNNTiny
        )
        backbone_args: dict[str, Any] = Field(default_factory=dict)

    @LTDETR_MODEL_REGISTRY.register(
        ModelAlias(
            name="dinov3/convnext-small-ltdetr-coco",
            downloadable_checkpoint=DownloadableCheckpoint(
                url=_DINOV3_CONVNEXT_SMALL_COCO_URL,
                sha256=_DINOV3_CONVNEXT_SMALL_COCO_SHA256,
            ),
        ),
        "dinov3/convnext-small-ltdetr",
    )
    class DINOv3ConvNeXtSmall(LTDETRBaseConfig.CNNSmall):
        version: Literal["v1"] = "v1"
        backbone_name: str = "dinov3/convnext-small"
        transformer: RTDETRTransformerv2Config | DFINETransformerConfig = Field(
            default_factory=LTDETRRTDETRTransformerv2Config.CNNSmall
        )
        backbone_args: dict[str, Any] = Field(default_factory=dict)

    @LTDETR_MODEL_REGISTRY.register("dinov3/convnext-small-notpretrained-ltdetr")
    class DINOv3ConvNeXtSmallNotPretrained(LTDETRBaseConfig.CNNSmall):
        version: Literal["v1"] = "v1"
        backbone_name: str = "dinov3/convnext-small-notpretrained"
        transformer: RTDETRTransformerv2Config | DFINETransformerConfig = Field(
            default_factory=LTDETRRTDETRTransformerv2Config.CNNSmall
        )
        backbone_args: dict[str, Any] = Field(default_factory=dict)

    @LTDETR_MODEL_REGISTRY.register("dinov3/convnext-small-eupe-ltdetr")
    class DINOv3ConvNeXtSmallEUPE(LTDETRBaseConfig.CNNSmall):
        version: Literal["v1"] = "v1"
        backbone_name: str = "dinov3/convnext-small-eupe"
        transformer: RTDETRTransformerv2Config | DFINETransformerConfig = Field(
            default_factory=LTDETRRTDETRTransformerv2Config.CNNSmall
        )
        backbone_args: dict[str, Any] = Field(default_factory=dict)

    @LTDETR_MODEL_REGISTRY.register(
        ModelAlias(
            name="dinov3/convnext-base-ltdetr-coco",
            downloadable_checkpoint=DownloadableCheckpoint(
                url=_DINOV3_CONVNEXT_BASE_COCO_URL,
                sha256=_DINOV3_CONVNEXT_BASE_COCO_SHA256,
            ),
        ),
        "dinov3/convnext-base-ltdetr",
    )
    class DINOv3ConvNeXtBase(LTDETRBaseConfig.CNNBase):
        version: Literal["v1"] = "v1"
        backbone_name: str = "dinov3/convnext-base"
        transformer: RTDETRTransformerv2Config | DFINETransformerConfig = Field(
            default_factory=LTDETRRTDETRTransformerv2Config.CNNBase
        )
        backbone_args: dict[str, Any] = Field(default_factory=dict)

    @LTDETR_MODEL_REGISTRY.register("dinov3/convnext-base-notpretrained-ltdetr")
    class DINOv3ConvNeXtBaseNotPretrained(LTDETRBaseConfig.CNNBase):
        version: Literal["v1"] = "v1"
        backbone_name: str = "dinov3/convnext-base-notpretrained"
        transformer: RTDETRTransformerv2Config | DFINETransformerConfig = Field(
            default_factory=LTDETRRTDETRTransformerv2Config.CNNBase
        )
        backbone_args: dict[str, Any] = Field(default_factory=dict)

    @LTDETR_MODEL_REGISTRY.register("dinov3/convnext-base-eupe-ltdetr")
    class DINOv3ConvNeXtBaseEUPE(LTDETRBaseConfig.CNNBase):
        version: Literal["v1"] = "v1"
        backbone_name: str = "dinov3/convnext-base-eupe"
        transformer: RTDETRTransformerv2Config | DFINETransformerConfig = Field(
            default_factory=LTDETRRTDETRTransformerv2Config.CNNBase
        )
        backbone_args: dict[str, Any] = Field(default_factory=dict)

    @LTDETR_MODEL_REGISTRY.register(
        ModelAlias(
            name="dinov3/convnext-large-ltdetr-coco",
            downloadable_checkpoint=DownloadableCheckpoint(
                url=_DINOV3_CONVNEXT_LARGE_COCO_URL,
                sha256=_DINOV3_CONVNEXT_LARGE_COCO_SHA256,
            ),
        ),
        "dinov3/convnext-large-ltdetr",
    )
    class DINOv3ConvNeXtLarge(LTDETRBaseConfig.CNNLarge):
        version: Literal["v1"] = "v1"
        backbone_name: str = "dinov3/convnext-large"
        transformer: RTDETRTransformerv2Config | DFINETransformerConfig = Field(
            default_factory=LTDETRRTDETRTransformerv2Config.CNNLarge
        )
        backbone_args: dict[str, Any] = Field(default_factory=dict)

    @LTDETR_MODEL_REGISTRY.register("dinov3/convnext-large-notpretrained-ltdetr")
    class DINOv3ConvNeXtLargeNotPretrained(LTDETRBaseConfig.CNNLarge):
        version: Literal["v1"] = "v1"
        backbone_name: str = "dinov3/convnext-large-notpretrained"
        transformer: RTDETRTransformerv2Config | DFINETransformerConfig = Field(
            default_factory=LTDETRRTDETRTransformerv2Config.CNNLarge
        )
        backbone_args: dict[str, Any] = Field(default_factory=dict)

    @LTDETR_MODEL_REGISTRY.register(
        ModelAlias(
            name="dinov3/vitt16-ltdetr-coco",
            downloadable_checkpoint=DownloadableCheckpoint(
                url=_DINOV3_VITT16_COCO_URL,
                sha256=_DINOV3_VITT16_COCO_SHA256,
            ),
        ),
        "dinov3/vitt16-ltdetr",
    )
    class DINOv3ViTTiny(LTDETRBaseConfig.ViTTiny):
        version: Literal["v1"] = "v1"
        backbone_name: str = "dinov3/vitt16"
        transformer: RTDETRTransformerv2Config | DFINETransformerConfig = Field(
            default_factory=LTDETRRTDETRTransformerv2Config.ViTTiny
        )
        backbone_wrapper: RTDETRBackboneWrapperConfig = Field(
            default_factory=LTDETRRTDETRBackboneWrapperConfig.ViTTiny
        )
        backbone_args: dict[str, Any] = Field(
            default_factory=lambda: {"patch_size": 16}
        )

    @LTDETR_MODEL_REGISTRY.register("dinov3/vitt16-notpretrained-ltdetr")
    class DINOv3ViTTinyNotPretrained(LTDETRBaseConfig.ViTTiny):
        version: Literal["v1"] = "v1"
        backbone_name: str = "dinov3/vitt16-notpretrained"
        transformer: RTDETRTransformerv2Config | DFINETransformerConfig = Field(
            default_factory=LTDETRRTDETRTransformerv2Config.ViTTiny
        )
        backbone_wrapper: RTDETRBackboneWrapperConfig = Field(
            default_factory=LTDETRRTDETRBackboneWrapperConfig.ViTTiny
        )
        backbone_args: dict[str, Any] = Field(
            default_factory=lambda: {"patch_size": 16}
        )

    @LTDETR_MODEL_REGISTRY.register("dinov3/vitt16-eupe-ltdetr")
    class DINOv3ViTTinyEUPE(LTDETRBaseConfig.ViTTiny):
        version: Literal["v1"] = "v1"
        backbone_name: str = "dinov3/vitt16-eupe"
        transformer: RTDETRTransformerv2Config | DFINETransformerConfig = Field(
            default_factory=LTDETRRTDETRTransformerv2Config.ViTTiny
        )
        backbone_wrapper: RTDETRBackboneWrapperConfig = Field(
            default_factory=LTDETRRTDETRBackboneWrapperConfig.ViTTiny
        )
        backbone_args: dict[str, Any] = Field(
            default_factory=lambda: {"patch_size": 16}
        )

    @LTDETR_MODEL_REGISTRY.register(
        ModelAlias(
            name="dinov3/vitt16plus-ltdetr-coco",
            downloadable_checkpoint=DownloadableCheckpoint(
                url=_DINOV3_VITT16PLUS_COCO_URL,
                sha256=_DINOV3_VITT16PLUS_COCO_SHA256,
            ),
        ),
        "dinov3/vitt16plus-ltdetr",
    )
    class DINOv3ViTTinyPlus(LTDETRBaseConfig.ViTTinyPlus):
        version: Literal["v1"] = "v1"
        backbone_name: str = "dinov3/vitt16plus"
        transformer: RTDETRTransformerv2Config | DFINETransformerConfig = Field(
            default_factory=LTDETRRTDETRTransformerv2Config.ViTTinyPlus
        )
        backbone_wrapper: RTDETRBackboneWrapperConfig = Field(
            default_factory=LTDETRRTDETRBackboneWrapperConfig.ViTTinyPlus
        )
        backbone_args: dict[str, Any] = Field(
            default_factory=lambda: {"patch_size": 16}
        )

    @LTDETR_MODEL_REGISTRY.register("dinov3/vitt16plus-notpretrained-ltdetr")
    class DINOv3ViTTinyPlusNotPretrained(LTDETRBaseConfig.ViTTinyPlus):
        version: Literal["v1"] = "v1"
        backbone_name: str = "dinov3/vitt16plus-notpretrained"
        transformer: RTDETRTransformerv2Config | DFINETransformerConfig = Field(
            default_factory=LTDETRRTDETRTransformerv2Config.ViTTinyPlus
        )
        backbone_wrapper: RTDETRBackboneWrapperConfig = Field(
            default_factory=LTDETRRTDETRBackboneWrapperConfig.ViTTinyPlus
        )
        backbone_args: dict[str, Any] = Field(
            default_factory=lambda: {"patch_size": 16}
        )

    @LTDETR_MODEL_REGISTRY.register(
        ModelAlias(
            name="dinov3/vits16-ltdetr-coco",
            downloadable_checkpoint=DownloadableCheckpoint(
                url=_DINOV3_VITS16_COCO_URL,
                sha256=_DINOV3_VITS16_COCO_SHA256,
            ),
        ),
        "dinov3/vits16-ltdetr",
    )
    class DINOv3ViTSmall(LTDETRBaseConfig.ViTSmall):
        version: Literal["v1"] = "v1"
        backbone_name: str = "dinov3/vits16"
        transformer: RTDETRTransformerv2Config | DFINETransformerConfig = Field(
            default_factory=LTDETRRTDETRTransformerv2Config.ViTSmall
        )
        backbone_wrapper: RTDETRBackboneWrapperConfig = Field(
            default_factory=LTDETRRTDETRBackboneWrapperConfig.ViTSmall
        )
        backbone_args: dict[str, Any] = Field(
            default_factory=lambda: {"patch_size": 16}
        )

        def tensorrt_export_policy(
            self, *, precision: Literal["fp32", "fp16"]
        ) -> TensorRTExportPolicy:
            # DINOv3 ViT-S overflows in FP16 attention. A strongly-typed network
            # keeps the FP32 attention scores from the ONNX export.
            return TensorRTExportPolicy(
                strongly_typed=precision == "fp16", fp32_attention_scores=False
            )

    @LTDETR_MODEL_REGISTRY.register("dinov3/vits16-notpretrained-ltdetr")
    class DINOv3ViTSmallNotPretrained(LTDETRBaseConfig.ViTSmall):
        version: Literal["v1"] = "v1"
        backbone_name: str = "dinov3/vits16-notpretrained"
        transformer: RTDETRTransformerv2Config | DFINETransformerConfig = Field(
            default_factory=LTDETRRTDETRTransformerv2Config.ViTSmall
        )
        backbone_wrapper: RTDETRBackboneWrapperConfig = Field(
            default_factory=LTDETRRTDETRBackboneWrapperConfig.ViTSmall
        )
        backbone_args: dict[str, Any] = Field(
            default_factory=lambda: {"patch_size": 16}
        )

        def tensorrt_export_policy(
            self, *, precision: Literal["fp32", "fp16"]
        ) -> TensorRTExportPolicy:
            # DINOv3 ViT-S overflows in FP16 attention. A strongly-typed network
            # keeps the FP32 attention scores from the ONNX export.
            return TensorRTExportPolicy(
                strongly_typed=precision == "fp16", fp32_attention_scores=False
            )

    @LTDETR_MODEL_REGISTRY.register("dinov3/vits16-eupe-ltdetr")
    class DINOv3ViTSmallEUPE(LTDETRBaseConfig.ViTSmall):
        version: Literal["v1"] = "v1"
        backbone_name: str = "dinov3/vits16-eupe"
        transformer: RTDETRTransformerv2Config | DFINETransformerConfig = Field(
            default_factory=LTDETRRTDETRTransformerv2Config.ViTSmall
        )
        backbone_wrapper: RTDETRBackboneWrapperConfig = Field(
            default_factory=LTDETRRTDETRBackboneWrapperConfig.ViTSmall
        )
        backbone_args: dict[str, Any] = Field(
            default_factory=lambda: {"patch_size": 16}
        )

        def tensorrt_export_policy(
            self, *, precision: Literal["fp32", "fp16"]
        ) -> TensorRTExportPolicy:
            # DINOv3 ViT-S overflows in FP16 attention. A strongly-typed network
            # keeps the FP32 attention scores from the ONNX export.
            return TensorRTExportPolicy(
                strongly_typed=precision == "fp16", fp32_attention_scores=False
            )

    @LTDETR_MODEL_REGISTRY.register("dinov3/vitb16-ltdetr")
    class DINOv3ViTBase(LTDETRBaseConfig.ViTBase):
        version: Literal["v1"] = "v1"
        backbone_name: str = "dinov3/vitb16"
        transformer: RTDETRTransformerv2Config | DFINETransformerConfig = Field(
            default_factory=LTDETRRTDETRTransformerv2Config.ViTBase
        )
        backbone_wrapper: RTDETRBackboneWrapperConfig = Field(
            default_factory=LTDETRRTDETRBackboneWrapperConfig.ViTBase
        )
        backbone_args: dict[str, Any] = Field(
            default_factory=lambda: {"patch_size": 16}
        )

    @LTDETR_MODEL_REGISTRY.register("dinov3/vitb16-notpretrained-ltdetr")
    class DINOv3ViTBaseNotPretrained(LTDETRBaseConfig.ViTBase):
        version: Literal["v1"] = "v1"
        backbone_name: str = "dinov3/vitb16-notpretrained"
        transformer: RTDETRTransformerv2Config | DFINETransformerConfig = Field(
            default_factory=LTDETRRTDETRTransformerv2Config.ViTBase
        )
        backbone_wrapper: RTDETRBackboneWrapperConfig = Field(
            default_factory=LTDETRRTDETRBackboneWrapperConfig.ViTBase
        )
        backbone_args: dict[str, Any] = Field(
            default_factory=lambda: {"patch_size": 16}
        )

    @LTDETR_MODEL_REGISTRY.register("dinov3/vitb16-eupe-ltdetr")
    class DINOv3ViTBaseEUPE(LTDETRBaseConfig.ViTBase):
        version: Literal["v1"] = "v1"
        backbone_name: str = "dinov3/vitb16-eupe"
        transformer: RTDETRTransformerv2Config | DFINETransformerConfig = Field(
            default_factory=LTDETRRTDETRTransformerv2Config.ViTBase
        )
        backbone_wrapper: RTDETRBackboneWrapperConfig = Field(
            default_factory=LTDETRRTDETRBackboneWrapperConfig.ViTBase
        )
        backbone_args: dict[str, Any] = Field(
            default_factory=lambda: {"patch_size": 16}
        )

    @LTDETR_MODEL_REGISTRY.register("dinov3/vitl16-ltdetr")
    class DINOv3ViTLarge(LTDETRBaseConfig.ViTLarge):
        version: Literal["v1"] = "v1"
        backbone_name: str = "dinov3/vitl16"
        transformer: RTDETRTransformerv2Config | DFINETransformerConfig = Field(
            default_factory=LTDETRRTDETRTransformerv2Config.ViTLarge
        )
        backbone_wrapper: RTDETRBackboneWrapperConfig = Field(
            default_factory=LTDETRRTDETRBackboneWrapperConfig.ViTLarge
        )
        backbone_args: dict[str, Any] = Field(
            default_factory=lambda: {"patch_size": 16}
        )

    @LTDETR_MODEL_REGISTRY.register("dinov3/vitl16-notpretrained-ltdetr")
    class DINOv3ViTLargeNotPretrained(LTDETRBaseConfig.ViTLarge):
        version: Literal["v1"] = "v1"
        backbone_name: str = "dinov3/vitl16-notpretrained"
        transformer: RTDETRTransformerv2Config | DFINETransformerConfig = Field(
            default_factory=LTDETRRTDETRTransformerv2Config.ViTLarge
        )
        backbone_wrapper: RTDETRBackboneWrapperConfig = Field(
            default_factory=LTDETRRTDETRBackboneWrapperConfig.ViTLarge
        )
        backbone_args: dict[str, Any] = Field(
            default_factory=lambda: {"patch_size": 16}
        )

    @LTDETR_MODEL_REGISTRY.register("dinov2/_vittest14-ltdetr")
    class ViTTest(LTDETRBaseConfig.ViTTest):
        version: Literal["v1"] = "v1"
        backbone_name: str = "dinov2/_vittest14"
        transformer: RTDETRTransformerv2Config | DFINETransformerConfig = Field(
            default_factory=LTDETRRTDETRTransformerv2Config.ViTTest
        )
        backbone_wrapper: RTDETRBackboneWrapperConfig = Field(
            default_factory=LTDETRRTDETRNoSTABackboneWrapperConfig.ViTTest
        )
        backbone_args: dict[str, Any] = Field(
            default_factory=lambda: {"patch_size": 14, "drop_path_rate": 0.0}
        )

    @LTDETR_MODEL_REGISTRY.register("dinov2/vits14-ltdetr")
    class DINOv2ViTSmall(LTDETRBaseConfig.ViTSmall):
        version: Literal["v1"] = "v1"
        backbone_name: str = "dinov2/vits14"
        transformer: RTDETRTransformerv2Config | DFINETransformerConfig = Field(
            default_factory=LTDETRRTDETRTransformerv2Config.ViTSmall
        )
        backbone_wrapper: RTDETRBackboneWrapperConfig = Field(
            default_factory=LTDETRRTDETRNoSTABackboneWrapperConfig.ViTSmall
        )
        backbone_args: dict[str, Any] = Field(
            default_factory=lambda: {"patch_size": 14, "drop_path_rate": 0.0}
        )

        def tensorrt_export_policy(
            self, *, precision: Literal["fp32", "fp16"]
        ) -> TensorRTExportPolicy:
            return TensorRTExportPolicy(
                strongly_typed=False, fp32_attention_scores=False
            )

    @LTDETR_MODEL_REGISTRY.register("dinov2/vits14-notpretrained-ltdetr")
    class DINOv2ViTSmallNotPretrained(LTDETRBaseConfig.ViTSmall):
        version: Literal["v1"] = "v1"
        backbone_name: str = "dinov2/vits14-notpretrained"
        transformer: RTDETRTransformerv2Config | DFINETransformerConfig = Field(
            default_factory=LTDETRRTDETRTransformerv2Config.ViTSmall
        )
        backbone_wrapper: RTDETRBackboneWrapperConfig = Field(
            default_factory=LTDETRRTDETRNoSTABackboneWrapperConfig.ViTSmall
        )
        backbone_args: dict[str, Any] = Field(
            default_factory=lambda: {"patch_size": 14, "drop_path_rate": 0.0}
        )

        def tensorrt_export_policy(
            self, *, precision: Literal["fp32", "fp16"]
        ) -> TensorRTExportPolicy:
            return TensorRTExportPolicy(
                strongly_typed=False, fp32_attention_scores=False
            )

    @LTDETR_MODEL_REGISTRY.register(
        ModelAlias(
            name="dinov2/vits14-noreg-ltdetr-coco",
            downloadable_checkpoint=DownloadableCheckpoint(
                url=_DINOV2_VITS14_NOREG_COCO_URL,
                sha256=_DINOV2_VITS14_NOREG_COCO_SHA256,
            ),
        ),
        "dinov2/vits14-noreg-ltdetr",
    )
    class DINOv2ViTSmallNoRegistersLegacy(
        LTDETRBaseConfig.DINOv2ViTSmallNoRegistersLegacy
    ):
        version: Literal["v1"] = "v1"
        backbone_name: str = "dinov2/vits14-noreg"
        transformer: RTDETRTransformerv2Config | DFINETransformerConfig = Field(
            default_factory=LTDETRRTDETRTransformerv2Config.DINOv2ViTSmallNoRegistersLegacy
        )
        backbone_wrapper: RTDETRBackboneWrapperConfig = Field(
            default_factory=LTDETRRTDETRNoSTABackboneWrapperConfig.DINOv2ViTSmallNoRegistersLegacy
        )
        backbone_args: dict[str, Any] = Field(
            default_factory=lambda: {"patch_size": 14, "drop_path_rate": 0.0}
        )

    @LTDETR_MODEL_REGISTRY.register("dinov2/vits14-noreg-notpretrained-ltdetr")
    class DINOv2ViTSmallNoRegistersLegacyNotPretrained(
        LTDETRBaseConfig.DINOv2ViTSmallNoRegistersLegacy
    ):
        version: Literal["v1"] = "v1"
        backbone_name: str = "dinov2/vits14-noreg-notpretrained"
        transformer: RTDETRTransformerv2Config | DFINETransformerConfig = Field(
            default_factory=LTDETRRTDETRTransformerv2Config.DINOv2ViTSmallNoRegistersLegacy
        )
        backbone_wrapper: RTDETRBackboneWrapperConfig = Field(
            default_factory=LTDETRRTDETRNoSTABackboneWrapperConfig.DINOv2ViTSmallNoRegistersLegacy
        )
        backbone_args: dict[str, Any] = Field(
            default_factory=lambda: {"patch_size": 14, "drop_path_rate": 0.0}
        )

    @LTDETR_MODEL_REGISTRY.register(
        "dinov2/vitb14-ltdetr",
    )
    class DINOv2ViTBase(LTDETRBaseConfig.ViTBase):
        version: Literal["v1"] = "v1"
        backbone_name: str = "dinov2/vitb14"
        transformer: RTDETRTransformerv2Config | DFINETransformerConfig = Field(
            default_factory=LTDETRRTDETRTransformerv2Config.ViTBase
        )
        backbone_wrapper: RTDETRBackboneWrapperConfig = Field(
            default_factory=LTDETRRTDETRNoSTABackboneWrapperConfig.ViTBase
        )
        backbone_args: dict[str, Any] = Field(
            default_factory=lambda: {"patch_size": 14, "drop_path_rate": 0.0}
        )

    @LTDETR_MODEL_REGISTRY.register("dinov2/vitb14-notpretrained-ltdetr")
    class DINOv2ViTBaseNotPretrained(LTDETRBaseConfig.ViTBase):
        version: Literal["v1"] = "v1"
        backbone_name: str = "dinov2/vitb14-notpretrained"
        transformer: RTDETRTransformerv2Config | DFINETransformerConfig = Field(
            default_factory=LTDETRRTDETRTransformerv2Config.ViTBase
        )
        backbone_wrapper: RTDETRBackboneWrapperConfig = Field(
            default_factory=LTDETRRTDETRNoSTABackboneWrapperConfig.ViTBase
        )
        backbone_args: dict[str, Any] = Field(
            default_factory=lambda: {"patch_size": 14, "drop_path_rate": 0.0}
        )

    @LTDETR_MODEL_REGISTRY.register(
        "dinov2/vitl14-ltdetr",
    )
    class DINOv2ViTLarge(LTDETRBaseConfig.ViTLarge):
        version: Literal["v1"] = "v1"
        backbone_name: str = "dinov2/vitl14"
        transformer: RTDETRTransformerv2Config | DFINETransformerConfig = Field(
            default_factory=LTDETRRTDETRTransformerv2Config.ViTLarge
        )
        backbone_wrapper: RTDETRBackboneWrapperConfig = Field(
            default_factory=LTDETRRTDETRNoSTABackboneWrapperConfig.ViTLarge
        )
        backbone_args: dict[str, Any] = Field(
            default_factory=lambda: {"patch_size": 14, "drop_path_rate": 0.0}
        )

    @LTDETR_MODEL_REGISTRY.register("dinov2/vitl14-notpretrained-ltdetr")
    class DINOv2ViTLargeNotPretrained(LTDETRBaseConfig.ViTLarge):
        version: Literal["v1"] = "v1"
        backbone_name: str = "dinov2/vitl14-notpretrained"
        transformer: RTDETRTransformerv2Config | DFINETransformerConfig = Field(
            default_factory=LTDETRRTDETRTransformerv2Config.ViTLarge
        )
        backbone_wrapper: RTDETRBackboneWrapperConfig = Field(
            default_factory=LTDETRRTDETRNoSTABackboneWrapperConfig.ViTLarge
        )
        backbone_args: dict[str, Any] = Field(
            default_factory=lambda: {"patch_size": 14, "drop_path_rate": 0.0}
        )

    @LTDETR_MODEL_REGISTRY.register(
        "dinov2/vitg14-ltdetr",
    )
    class DINOv2ViTGiant(LTDETRBaseConfig.ViTGiant):
        version: Literal["v1"] = "v1"
        backbone_name: str = "dinov2/vitg14"
        transformer: RTDETRTransformerv2Config | DFINETransformerConfig = Field(
            default_factory=LTDETRRTDETRTransformerv2Config.ViTGiant
        )
        backbone_wrapper: RTDETRBackboneWrapperConfig = Field(
            default_factory=LTDETRRTDETRNoSTABackboneWrapperConfig.ViTGiant
        )
        backbone_args: dict[str, Any] = Field(
            default_factory=lambda: {"patch_size": 14, "drop_path_rate": 0.0}
        )

    @LTDETR_MODEL_REGISTRY.register("dinov2/vitg14-notpretrained-ltdetr")
    class DINOv2ViTGiantNotPretrained(LTDETRBaseConfig.ViTGiant):
        version: Literal["v1"] = "v1"
        backbone_name: str = "dinov2/vitg14-notpretrained"
        transformer: RTDETRTransformerv2Config | DFINETransformerConfig = Field(
            default_factory=LTDETRRTDETRTransformerv2Config.ViTGiant
        )
        backbone_wrapper: RTDETRBackboneWrapperConfig = Field(
            default_factory=LTDETRRTDETRNoSTABackboneWrapperConfig.ViTGiant
        )
        backbone_args: dict[str, Any] = Field(
            default_factory=lambda: {"patch_size": 14, "drop_path_rate": 0.0}
        )


class LTDETRv2ConfigRegistry(ConfigsNamespace):
    # Legacy edgecrafter/ names are not listed but must stay registered because existing
    # checkpoints store them as model_name.

    @LTDETR_MODEL_REGISTRY.register(
        "dinov2/_vittest14-ltdetrv2", include_in_model_list=False
    )
    class ViTTestV2(LTDETRBaseConfig.ViTTest):
        version: Literal["v2"] = "v2"
        backbone_name: str = "dinov2/_vittest14"
        transformer: RTDETRTransformerv2Config | DFINETransformerConfig = Field(
            default_factory=LTDETRDFINETransformerConfig.ViTTest
        )
        backbone_wrapper: RTDETRBackboneWrapperConfig = Field(
            default_factory=LTDETRRTDETRNoSTABackboneWrapperConfig.ViTTest
        )
        backbone_args: dict[str, Any] = Field(
            default_factory=lambda: {"patch_size": 14, "drop_path_rate": 0.0}
        )

    @LTDETR_MODEL_REGISTRY.register(
        "ltdetrv2-s",
        ModelAlias(
            name="ltdetrv2-s-coco",
            downloadable_checkpoint=DownloadableCheckpoint(
                url=_ECVITT_COCO_URL,
                sha256=_ECVITT_COCO_SHA256,
            ),
        ),
    )
    @LTDETR_MODEL_REGISTRY.register(
        "edgecrafter/ecvitt-ltdetr",
        ModelAlias(
            name="edgecrafter/ecvitt-ltdetr-coco",
            downloadable_checkpoint=DownloadableCheckpoint(
                url=_ECVITT_COCO_URL,
                sha256=_ECVITT_COCO_SHA256,
            ),
        ),
        include_in_model_list=False,
    )
    class EdgeCrafterECViTTiny(LTDETRBaseConfig.ViTTiny):
        version: Literal["v2"] = "v2"
        backbone_name: str = "edgecrafter/ecvitt"
        transformer: DFINETransformerConfig = Field(
            default_factory=LTDETRDFINETransformerConfig.ViTTiny
        )
        backbone_wrapper: ECViTBackboneWrapperConfig = Field(
            default_factory=ECViTBackboneWrapperConfig
        )
        backbone_args: dict[str, Any] = Field(
            default_factory=lambda: {"patch_size": 16}
        )

    @LTDETR_MODEL_REGISTRY.register(
        "_ltdetrv2-s-notpretrained", include_in_model_list=False
    )
    class EdgeCrafterECViTTinyNotPretrained(LTDETRBaseConfig.ViTTiny):
        version: Literal["v2"] = "v2"
        backbone_name: str = "edgecrafter/_ecvitt-notpretrained"
        transformer: DFINETransformerConfig = Field(
            default_factory=LTDETRDFINETransformerConfig.ViTTiny
        )
        backbone_wrapper: ECViTBackboneWrapperConfig = Field(
            default_factory=ECViTBackboneWrapperConfig
        )
        backbone_args: dict[str, Any] = Field(
            default_factory=lambda: {"patch_size": 16}
        )

    @LTDETR_MODEL_REGISTRY.register(
        "ltdetrv2-m",
        ModelAlias(
            name="ltdetrv2-m-coco",
            downloadable_checkpoint=DownloadableCheckpoint(
                url=_ECVITTPLUS_COCO_URL,
                sha256=_ECVITTPLUS_COCO_SHA256,
            ),
        ),
    )
    @LTDETR_MODEL_REGISTRY.register(
        "edgecrafter/ecvittplus-ltdetr",
        ModelAlias(
            name="edgecrafter/ecvittplus-ltdetr-coco",
            downloadable_checkpoint=DownloadableCheckpoint(
                url=_ECVITTPLUS_COCO_URL,
                sha256=_ECVITTPLUS_COCO_SHA256,
            ),
        ),
        include_in_model_list=False,
    )
    class EdgeCrafterECViTTinyPlus(LTDETRBaseConfig.ViTTinyPlus):
        version: Literal["v2"] = "v2"
        backbone_name: str = "edgecrafter/ecvittplus"
        transformer: DFINETransformerConfig = Field(
            default_factory=LTDETRDFINETransformerConfig.ViTTinyPlus
        )
        backbone_wrapper: ECViTBackboneWrapperConfig = Field(
            default_factory=ECViTBackboneWrapperConfig
        )
        backbone_args: dict[str, Any] = Field(
            default_factory=lambda: {"patch_size": 16}
        )

    @LTDETR_MODEL_REGISTRY.register(
        "ltdetrv2-l",
        ModelAlias(
            name="ltdetrv2-l-coco",
            downloadable_checkpoint=DownloadableCheckpoint(
                url=_ECVITS_COCO_URL,
                sha256=_ECVITS_COCO_SHA256,
            ),
        ),
    )
    @LTDETR_MODEL_REGISTRY.register(
        "edgecrafter/ecvits-ltdetr",
        ModelAlias(
            name="edgecrafter/ecvits-ltdetr-coco",
            downloadable_checkpoint=DownloadableCheckpoint(
                url=_ECVITS_COCO_URL,
                sha256=_ECVITS_COCO_SHA256,
            ),
        ),
        include_in_model_list=False,
    )
    class EdgeCrafterECViTSmall(LTDETRBaseConfig.ViTTinyPlus):
        version: Literal["v2"] = "v2"
        backbone_name: str = "edgecrafter/ecvits"
        transformer: DFINETransformerConfig = Field(
            default_factory=LTDETRDFINETransformerConfig.ViTTinyPlus
        )
        backbone_wrapper: ECViTBackboneWrapperConfig = Field(
            default_factory=ECViTBackboneWrapperConfig
        )
        backbone_args: dict[str, Any] = Field(
            default_factory=lambda: {"patch_size": 16}
        )

    @LTDETR_MODEL_REGISTRY.register(
        "ltdetrv2-x",
    )
    @LTDETR_MODEL_REGISTRY.register(
        "edgecrafter/ecvitsplus-ltdetr",
        include_in_model_list=False,
    )
    class EdgeCrafterECViTSmallPlus(LTDETRBaseConfig.ViTTinyPlus):
        version: Literal["v2"] = "v2"
        backbone_name: str = "edgecrafter/ecvitsplus"
        transformer: DFINETransformerConfig = Field(
            default_factory=LTDETRDFINETransformerConfig.ViTTinyPlus
        )
        backbone_wrapper: ECViTBackboneWrapperConfig = Field(
            default_factory=ECViTBackboneWrapperConfig
        )
        backbone_args: dict[str, Any] = Field(
            default_factory=lambda: {"patch_size": 16}
        )

    @LTDETR_MODEL_REGISTRY.register(
        "_ltdetrv2-s-noencoder", include_in_model_list=False
    )
    class EdgeCrafterECViTTinyNoEncoder(EdgeCrafterECViTTiny):
        hybrid_encoder: HybridEncoderConfig | ProjectionEncoderConfig = Field(
            default_factory=LTDETRProjectionEncoderConfig.ViTTiny
        )

    @LTDETR_MODEL_REGISTRY.register(
        "_ltdetrv2-m-noencoder", include_in_model_list=False
    )
    class EdgeCrafterECViTTinyPlusNoEncoder(EdgeCrafterECViTTinyPlus):
        hybrid_encoder: HybridEncoderConfig | ProjectionEncoderConfig = Field(
            default_factory=LTDETRProjectionEncoderConfig.ViTTinyPlus
        )

    @LTDETR_MODEL_REGISTRY.register(
        "_ltdetrv2-l-noencoder", include_in_model_list=False
    )
    class EdgeCrafterECViTSmallNoEncoder(EdgeCrafterECViTSmall):
        hybrid_encoder: HybridEncoderConfig | ProjectionEncoderConfig = Field(
            default_factory=LTDETRProjectionEncoderConfig.ViTTinyPlus
        )

    @LTDETR_MODEL_REGISTRY.register(
        "_ltdetrv2-x-noencoder", include_in_model_list=False
    )
    class EdgeCrafterECViTSmallPlusNoEncoder(EdgeCrafterECViTSmallPlus):
        hybrid_encoder: HybridEncoderConfig | ProjectionEncoderConfig = Field(
            default_factory=LTDETRProjectionEncoderConfig.ViTTinyPlus
        )
