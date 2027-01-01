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
from lightly_train._configs.model_registry import ModelRegistry
from lightly_train._task_models.ltdetr_components.config import (
    LTDETRBaseConfig,
    LTDETRConfig,
    LTDETRRTDETRBackboneWrapperConfig,
    LTDETRRTDETRNoSTABackboneWrapperConfig,
    LTDETRRTDETRTransformerv2OBBConfig,
    RTDETRBackboneWrapperConfig,
    RTDETRTransformerv2OBBConfig,
)

LTDETR_OBB_MODEL_REGISTRY: ModelRegistry[LTDETRConfig] = ModelRegistry()


class LTDETROBBConfigRegistry(ConfigsNamespace):
    @LTDETR_OBB_MODEL_REGISTRY.register(
        "dinov3/_vittest16-ltdetr-obb", include_in_model_list=False
    )
    class DINOv3ViTTest(LTDETRBaseConfig.ViTTest):
        version: Literal["v1"] = "v1"
        backbone_name: str = "dinov3/_vittest16"
        transformer: RTDETRTransformerv2OBBConfig = Field(
            default_factory=LTDETRRTDETRTransformerv2OBBConfig.ViTTest
        )
        backbone_wrapper: RTDETRBackboneWrapperConfig = Field(
            default_factory=LTDETRRTDETRNoSTABackboneWrapperConfig.ViTTest
        )
        backbone_args: dict[str, Any] = Field(
            default_factory=lambda: {"patch_size": 16}
        )

    @LTDETR_OBB_MODEL_REGISTRY.register("dinov3/vitt16-ltdetr-obb")
    class DINOv3ViTTiny(LTDETRBaseConfig.ViTTiny):
        version: Literal["v1"] = "v1"
        backbone_name: str = "dinov3/vitt16"
        transformer: RTDETRTransformerv2OBBConfig = Field(
            default_factory=LTDETRRTDETRTransformerv2OBBConfig.ViTTiny
        )
        backbone_wrapper: RTDETRBackboneWrapperConfig = Field(
            default_factory=LTDETRRTDETRBackboneWrapperConfig.ViTTiny
        )
        backbone_args: dict[str, Any] = Field(
            default_factory=lambda: {"patch_size": 16}
        )

    @LTDETR_OBB_MODEL_REGISTRY.register("dinov3/vits16plus-ltdetr-obb")
    class DINOv3ViTSmallPlus(LTDETRBaseConfig.ViTSmallPlusOBB):
        version: Literal["v1"] = "v1"
        backbone_name: str = "dinov3/vits16plus"
        transformer: RTDETRTransformerv2OBBConfig = Field(
            default_factory=LTDETRRTDETRTransformerv2OBBConfig.ViTSmallPlus
        )
        backbone_wrapper: RTDETRBackboneWrapperConfig = Field(
            default_factory=LTDETRRTDETRBackboneWrapperConfig.ViTSmallPlusOBB
        )
        backbone_args: dict[str, Any] = Field(
            default_factory=lambda: {"patch_size": 16}
        )

    @LTDETR_OBB_MODEL_REGISTRY.register("dinov3/vitl16-sat493m-ltdetr-obb")
    class DINOv3ViTLargeSAT493M(LTDETRBaseConfig.ViTLarge):
        version: Literal["v1"] = "v1"
        backbone_name: str = "dinov3/vitl16-sat493m"
        transformer: RTDETRTransformerv2OBBConfig = Field(
            default_factory=LTDETRRTDETRTransformerv2OBBConfig.ViTLarge
        )
        backbone_wrapper: RTDETRBackboneWrapperConfig = Field(
            default_factory=LTDETRRTDETRBackboneWrapperConfig.ViTLarge
        )
        backbone_args: dict[str, Any] = Field(
            default_factory=lambda: {"patch_size": 16}
        )
