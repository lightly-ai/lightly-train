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
    DFINETransformerConfig,
    ECViTBackboneWrapperConfig,
    LTDETRBaseConfig,
    LTDETRConfig,
    LTDETRDFINETransformerConfig,
)

LTDETR_SEG_MODEL_REGISTRY: ModelRegistry[LTDETRConfig] = ModelRegistry()

# COCO-pretrained ECViT LT-DETR instance-segmentation weights. The URLs are paths
# relative to DOWNLOADABLE_MODEL_BASE_URL.
_LTDETRV2_SEG_S_COCO_URL = (
    "ecvit_ltdetrv2_seg_coco/edgecrafter_ecvitt_ltdetr_seg_coco_260721_5c7e0089.pt"
)
_LTDETRV2_SEG_S_COCO_SHA256 = (
    "5c7e00895e10a5b8a14cb9ad1c164232a16af302719fd7a2f7de241264155c15"
)
_LTDETRV2_SEG_M_COCO_URL = (
    "ecvit_ltdetrv2_seg_coco/edgecrafter_ecvittplus_ltdetr_seg_coco_260722_4527278b.pt"
)
_LTDETRV2_SEG_M_COCO_SHA256 = (
    "4527278b7e1d819fecbf72fb90554f665a506f178ef30b32f22c227107970384"
)
_LTDETRV2_SEG_L_COCO_URL = (
    "ecvit_ltdetrv2_seg_coco/edgecrafter_ecvits_ltdetr_seg_coco_260721_601b9d8b.pt"
)
_LTDETRV2_SEG_L_COCO_SHA256 = (
    "601b9d8b51d73105ad11feae0dfc4d8d085a12d0afac3f991e7d83f9f493d58b"
)
_LTDETRV2_SEG_X_COCO_URL = (
    "ecvit_ltdetrv2_seg_coco/edgecrafter_ecvitsplus_ltdetr_seg_coco_260721_d55b16f4.pt"
)
_LTDETRV2_SEG_X_COCO_SHA256 = (
    "d55b16f48f05f18e6dd03e3c5c2a3894d0bdeaf468dc80280a727edf5086edcd"
)


class LTDETRv2ConfigRegistry(ConfigsNamespace):
    # Legacy edgecrafter/ names are not listed but must stay registered because existing
    # checkpoints store them as model_name.

    @LTDETR_SEG_MODEL_REGISTRY.register(
        "edgecrafter/_ecvittest-ltdetr-seg", include_in_model_list=False
    )
    class EdgeCrafterECViTTest(LTDETRBaseConfig.ViTTest):
        version: Literal["v2"] = "v2"
        backbone_name: str = "edgecrafter/_ecvittest-notpretrained"
        transformer: DFINETransformerConfig = Field(
            default_factory=LTDETRDFINETransformerConfig.ViTTest
        )
        backbone_wrapper: ECViTBackboneWrapperConfig = Field(
            default_factory=ECViTBackboneWrapperConfig
        )
        backbone_args: dict[str, Any] = Field(
            default_factory=lambda: {"patch_size": 16}
        )

    @LTDETR_SEG_MODEL_REGISTRY.register(
        "ltdetrv2-seg-s",
        ModelAlias(
            name="ltdetrv2-seg-s-coco",
            downloadable_checkpoint=DownloadableCheckpoint(
                url=_LTDETRV2_SEG_S_COCO_URL,
                sha256=_LTDETRV2_SEG_S_COCO_SHA256,
            ),
        ),
    )
    @LTDETR_SEG_MODEL_REGISTRY.register(
        "edgecrafter/ecvitt-ltdetr-seg",
        ModelAlias(
            name="edgecrafter/ecvitt-ltdetr-seg-coco",
            downloadable_checkpoint=DownloadableCheckpoint(
                url=_LTDETRV2_SEG_S_COCO_URL,
                sha256=_LTDETRV2_SEG_S_COCO_SHA256,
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

    @LTDETR_SEG_MODEL_REGISTRY.register(
        "_ltdetrv2-seg-s-notpretrained", include_in_model_list=False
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

    @LTDETR_SEG_MODEL_REGISTRY.register(
        "ltdetrv2-seg-m",
        ModelAlias(
            name="ltdetrv2-seg-m-coco",
            downloadable_checkpoint=DownloadableCheckpoint(
                url=_LTDETRV2_SEG_M_COCO_URL,
                sha256=_LTDETRV2_SEG_M_COCO_SHA256,
            ),
        ),
    )
    @LTDETR_SEG_MODEL_REGISTRY.register(
        "edgecrafter/ecvittplus-ltdetr-seg",
        ModelAlias(
            name="edgecrafter/ecvittplus-ltdetr-seg-coco",
            downloadable_checkpoint=DownloadableCheckpoint(
                url=_LTDETRV2_SEG_M_COCO_URL,
                sha256=_LTDETRV2_SEG_M_COCO_SHA256,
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

    @LTDETR_SEG_MODEL_REGISTRY.register(
        "ltdetrv2-seg-l",
        ModelAlias(
            name="ltdetrv2-seg-l-coco",
            downloadable_checkpoint=DownloadableCheckpoint(
                url=_LTDETRV2_SEG_L_COCO_URL,
                sha256=_LTDETRV2_SEG_L_COCO_SHA256,
            ),
        ),
    )
    @LTDETR_SEG_MODEL_REGISTRY.register(
        "edgecrafter/ecvits-ltdetr-seg",
        ModelAlias(
            name="edgecrafter/ecvits-ltdetr-seg-coco",
            downloadable_checkpoint=DownloadableCheckpoint(
                url=_LTDETRV2_SEG_L_COCO_URL,
                sha256=_LTDETRV2_SEG_L_COCO_SHA256,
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

    @LTDETR_SEG_MODEL_REGISTRY.register(
        "ltdetrv2-seg-x",
        ModelAlias(
            name="ltdetrv2-seg-x-coco",
            downloadable_checkpoint=DownloadableCheckpoint(
                url=_LTDETRV2_SEG_X_COCO_URL,
                sha256=_LTDETRV2_SEG_X_COCO_SHA256,
            ),
        ),
    )
    @LTDETR_SEG_MODEL_REGISTRY.register(
        "edgecrafter/ecvitsplus-ltdetr-seg",
        ModelAlias(
            name="edgecrafter/ecvitsplus-ltdetr-seg-coco",
            downloadable_checkpoint=DownloadableCheckpoint(
                url=_LTDETRV2_SEG_X_COCO_URL,
                sha256=_LTDETRV2_SEG_X_COCO_SHA256,
            ),
        ),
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
