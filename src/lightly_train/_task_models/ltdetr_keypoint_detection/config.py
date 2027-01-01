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
from lightly_train._task_models.ltdetr_components.config import (
    ECViTBackboneWrapperConfig,
    LTDETRBaseConfig,
    LTDETRConfig,
    LTDETRPoseTransformerConfig,
    LTDETRPostProcessorConfig,
    PoseTransformerConfig,
    RTDETRPostProcessorConfig,
)

LTDETR_POSE_MODEL_REGISTRY: ModelRegistry[LTDETRConfig] = ModelRegistry()

# COCO-pretrained ECViT LT-DETR keypoint-detection weights. The URL is a path relative
# to DOWNLOADABLE_MODEL_BASE_URL.
_LTDETRV2_POSE_S_COCO_URL = (
    "ecvit_ltdetrv2_pose_coco/edgecrafter_ecvitt_ltdetr_pose_coco_270101_cd03bca6.pt"
)
_LTDETRV2_POSE_S_COCO_SHA256 = (
    "cd03bca693051ac24e8c5f0158641ba1569ce6018930e6756ac1838eb6c0d2a6"
)


class LTDETRv2PoseConfigRegistry(ConfigsNamespace):
    @LTDETR_POSE_MODEL_REGISTRY.register(
        "_ltdetrv2-pose-test", include_in_model_list=False
    )
    class EdgeCrafterECViTTest(LTDETRBaseConfig.ViTTest):
        version: Literal["v2"] = "v2"
        backbone_name: str = "edgecrafter/_ecvittest-notpretrained"
        transformer: PoseTransformerConfig = Field(
            default_factory=LTDETRPoseTransformerConfig.ViTTest
        )
        backbone_wrapper: ECViTBackboneWrapperConfig = Field(
            default_factory=ECViTBackboneWrapperConfig
        )
        backbone_args: dict[str, Any] = Field(
            default_factory=lambda: {"patch_size": 16}
        )

    @LTDETR_POSE_MODEL_REGISTRY.register(
        "ltdetrv2-pose-s",
        ModelAlias(
            name="ltdetrv2-pose-s-coco",
            downloadable_checkpoint=DownloadableCheckpoint(
                url=_LTDETRV2_POSE_S_COCO_URL,
                sha256=_LTDETRV2_POSE_S_COCO_SHA256,
            ),
        ),
    )
    class EdgeCrafterECViTTiny(LTDETRBaseConfig.ViTTiny):
        version: Literal["v2"] = "v2"
        backbone_name: str = "edgecrafter/ecvitt"
        transformer: PoseTransformerConfig = Field(
            default_factory=LTDETRPoseTransformerConfig.ViTTiny
        )
        rtdetr_postprocessor: RTDETRPostProcessorConfig = Field(
            default_factory=LTDETRPostProcessorConfig.Pose
        )
        backbone_wrapper: ECViTBackboneWrapperConfig = Field(
            default_factory=ECViTBackboneWrapperConfig
        )
        backbone_args: dict[str, Any] = Field(
            default_factory=lambda: {"patch_size": 16}
        )

    @LTDETR_POSE_MODEL_REGISTRY.register(
        "_ltdetrv2-pose-s-notpretrained", include_in_model_list=False
    )
    class EdgeCrafterECViTTinyNotPretrained(LTDETRBaseConfig.ViTTiny):
        version: Literal["v2"] = "v2"
        backbone_name: str = "edgecrafter/_ecvitt-notpretrained"
        transformer: PoseTransformerConfig = Field(
            default_factory=LTDETRPoseTransformerConfig.ViTTiny
        )
        rtdetr_postprocessor: RTDETRPostProcessorConfig = Field(
            default_factory=LTDETRPostProcessorConfig.Pose
        )
        backbone_wrapper: ECViTBackboneWrapperConfig = Field(
            default_factory=ECViTBackboneWrapperConfig
        )
        backbone_args: dict[str, Any] = Field(
            default_factory=lambda: {"patch_size": 16}
        )

    @LTDETR_POSE_MODEL_REGISTRY.register("ltdetrv2-pose-m")
    class EdgeCrafterECViTTinyPlus(LTDETRBaseConfig.ViTTinyPlus):
        version: Literal["v2"] = "v2"
        backbone_name: str = "edgecrafter/ecvittplus"
        transformer: PoseTransformerConfig = Field(
            default_factory=LTDETRPoseTransformerConfig.ViTTinyPlus
        )
        rtdetr_postprocessor: RTDETRPostProcessorConfig = Field(
            default_factory=LTDETRPostProcessorConfig.Pose
        )
        backbone_wrapper: ECViTBackboneWrapperConfig = Field(
            default_factory=ECViTBackboneWrapperConfig
        )
        backbone_args: dict[str, Any] = Field(
            default_factory=lambda: {"patch_size": 16}
        )

    @LTDETR_POSE_MODEL_REGISTRY.register("ltdetrv2-pose-l")
    class EdgeCrafterECViTSmall(LTDETRBaseConfig.ViTTinyPlus):
        version: Literal["v2"] = "v2"
        backbone_name: str = "edgecrafter/ecvits"
        transformer: PoseTransformerConfig = Field(
            default_factory=LTDETRPoseTransformerConfig.ViTSmall
        )
        rtdetr_postprocessor: RTDETRPostProcessorConfig = Field(
            default_factory=LTDETRPostProcessorConfig.Pose
        )
        backbone_wrapper: ECViTBackboneWrapperConfig = Field(
            default_factory=ECViTBackboneWrapperConfig
        )
        backbone_args: dict[str, Any] = Field(
            default_factory=lambda: {"patch_size": 16}
        )

    @LTDETR_POSE_MODEL_REGISTRY.register("ltdetrv2-pose-x")
    class EdgeCrafterECViTSmallPlus(LTDETRBaseConfig.ViTTinyPlus):
        version: Literal["v2"] = "v2"
        backbone_name: str = "edgecrafter/ecvitsplus"
        transformer: PoseTransformerConfig = Field(
            default_factory=LTDETRPoseTransformerConfig.ViTSmallPlus
        )
        rtdetr_postprocessor: RTDETRPostProcessorConfig = Field(
            default_factory=LTDETRPostProcessorConfig.Pose
        )
        backbone_wrapper: ECViTBackboneWrapperConfig = Field(
            default_factory=ECViTBackboneWrapperConfig
        )
        backbone_args: dict[str, Any] = Field(
            default_factory=lambda: {"patch_size": 16}
        )
