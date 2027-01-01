#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

from abc import abstractmethod
from typing import Any, Literal

import torch
from pydantic import Field
from typing_extensions import Annotated

from lightly_train._configs.config import ConfigsNamespace, PydanticConfig
from lightly_train._export.export_openvino import OpenVINOExportPolicy
from lightly_train._export.export_tensorrt import (
    TensorRTExportPolicy,
    TensorRTInt8Policy,
)
from lightly_train._export.onnx_helpers import check_model_input_spec_requirements
from lightly_train._task_models.task_model_io import ModelInputSpec, TensorSpec


class HybridEncoderConfig(PydanticConfig):
    in_channels: list[int]
    feat_strides: list[int] | Literal["auto"]
    hidden_dim: int
    use_encoder_idx: list[int]
    num_encoder_layers: int
    nhead: int
    dim_feedforward: int
    dropout: float
    enc_act: str
    expansion: float
    depth_mult: float
    act: str
    upsample: bool
    state_dict_ignore_keys: set[str] = Field(default_factory=set)

    def resolve_auto(self, patch_size: int | None) -> None:
        patch_size = patch_size or 16
        if self.feat_strides == "auto":
            self.feat_strides = [
                int(patch_size * (2 ** (i - 1))) for i in range(len(self.in_channels))
            ]


class LTDETRHybridEncoderConfig(ConfigsNamespace):
    class CNNTiny(HybridEncoderConfig):
        in_channels: list[int] = [192, 384, 768]
        feat_strides: list[int] = [8, 16, 32]
        hidden_dim: int = 384
        use_encoder_idx: list[int] = [2]
        num_encoder_layers: int = 1
        nhead: int = 8
        dim_feedforward: int = 2048
        dropout: float = 0.0
        enc_act: str = "gelu"
        expansion: float = 1.0
        depth_mult: float = 1
        act: str = "silu"
        upsample: bool = True

    class CNNSmall(HybridEncoderConfig):
        in_channels: list[int] = [192, 384, 768]
        feat_strides: list[int] = [8, 16, 32]
        hidden_dim: int = 384
        use_encoder_idx: list[int] = [2]
        num_encoder_layers: int = 1
        nhead: int = 8
        dim_feedforward: int = 2048
        dropout: float = 0.0
        enc_act: str = "gelu"
        expansion: float = 1.0
        depth_mult: float = 1
        act: str = "silu"
        upsample: bool = True

    class CNNBase(HybridEncoderConfig):
        in_channels: list[int] = [256, 512, 1024]
        feat_strides: list[int] = [8, 16, 32]
        hidden_dim: int = 384
        use_encoder_idx: list[int] = [2]
        num_encoder_layers: int = 1
        nhead: int = 8
        dim_feedforward: int = 2048
        dropout: float = 0.0
        enc_act: str = "gelu"
        expansion: float = 1.0
        depth_mult: float = 1
        act: str = "silu"
        upsample: bool = True

    class CNNLarge(HybridEncoderConfig):
        in_channels: list[int] = [384, 768, 1536]
        feat_strides: list[int] = [8, 16, 32]
        hidden_dim: int = 384
        use_encoder_idx: list[int] = [2]
        num_encoder_layers: int = 1
        nhead: int = 8
        dim_feedforward: int = 2048
        dropout: float = 0.0
        enc_act: str = "gelu"
        expansion: float = 1.0
        depth_mult: float = 1
        act: str = "silu"
        upsample: bool = True

    class ViTTest(HybridEncoderConfig):
        in_channels: list[int] = [8, 8, 8]
        feat_strides: list[int] | Literal["auto"] = "auto"
        hidden_dim: int = 8
        use_encoder_idx: list[int] = [2]
        num_encoder_layers: int = 1
        nhead: int = 1
        dim_feedforward: int = 32
        dropout: float = 0.0
        enc_act: str = "gelu"
        expansion: float = 1.0
        depth_mult: float = 1.0
        act: str = "silu"
        upsample: bool = True

    class ViTTiny(HybridEncoderConfig):
        in_channels: list[int] = [192, 192, 192]
        feat_strides: list[int] | Literal["auto"] = "auto"
        hidden_dim: int = 192
        use_encoder_idx: list[int] = [2]
        num_encoder_layers: int = 1
        nhead: int = 8
        dim_feedforward: int = 512
        dropout: float = 0.0
        enc_act: str = "gelu"
        expansion: float = 0.34
        depth_mult: float = 0.67
        act: str = "silu"
        upsample: bool = True

    class ViTTinyPlus(HybridEncoderConfig):
        in_channels: list[int] = [256, 256, 256]
        feat_strides: list[int] | Literal["auto"] = "auto"
        hidden_dim: int = 256
        use_encoder_idx: list[int] = [2]
        num_encoder_layers: int = 1
        nhead: int = 8
        dim_feedforward: int = 512
        dropout: float = 0.0
        enc_act: str = "gelu"
        expansion: float = 0.67
        depth_mult: float = 1.0
        act: str = "silu"
        upsample: bool = True

    class ViTSmall(HybridEncoderConfig):
        in_channels: list[int] = [224, 224, 224]
        feat_strides: list[int] | Literal["auto"] = "auto"
        hidden_dim: int = 224
        use_encoder_idx: list[int] = [2]
        num_encoder_layers: int = 1
        nhead: int = 8
        dim_feedforward: int = 896
        dropout: float = 0.0
        enc_act: str = "gelu"
        expansion: float = 1.0
        depth_mult: float = 1.0
        act: str = "silu"
        upsample: bool = True

    # Same size as the encoder of RiO-DETR-X:
    # https://github.com/RicePasteM/RiO-DETR/blob/main/configs/rtdetrv2_obb/rtdetrv2_obb_hgnetv2_x_dota_1_ss.yml
    class ViTSmallPlusOBB(HybridEncoderConfig):
        in_channels: list[int] = [384, 384, 384]
        feat_strides: list[int] | Literal["auto"] = "auto"
        hidden_dim: int = 384
        use_encoder_idx: list[int] = [2]
        num_encoder_layers: int = 1
        nhead: int = 8
        dim_feedforward: int = 2048
        dropout: float = 0.0
        enc_act: str = "gelu"
        expansion: float = 1.0
        depth_mult: float = 0.67
        act: str = "silu"
        upsample: bool = True

    class DINOv2ViTSmallNoRegistersLegacy(HybridEncoderConfig):
        in_channels: list[int] = [384, 384, 384]
        feat_strides: list[int] = [14, 14, 14]
        hidden_dim: int = 384
        use_encoder_idx: list[int] = [2]
        num_encoder_layers: int = 1
        nhead: int = 8
        dim_feedforward: int = 2048
        dropout: float = 0.0
        enc_act: str = "gelu"
        expansion: float = 1.0
        depth_mult: float = 1.0
        act: str = "silu"
        # The original checkpoint carries real (but unused) downsample_convs
        # weights. We don't allocate that module (upsample=False, since all 3
        # backbone taps already share the same spatial resolution at stride
        # 14), so its checkpoint keys are dropped before the strict state_dict
        # load.
        upsample: bool = False
        state_dict_ignore_keys: set[str] = Field(
            default_factory=lambda: {"downsample_convs."}
        )

    class ViTBase(HybridEncoderConfig):
        in_channels: list[int] = [768, 768, 768]
        feat_strides: list[int] | Literal["auto"] = "auto"
        hidden_dim: int = 768
        use_encoder_idx: list[int] = [2]
        num_encoder_layers: int = 1
        nhead: int = 8
        dim_feedforward: int = 3072
        dropout: float = 0.0
        enc_act: str = "gelu"
        expansion: float = 1.0
        depth_mult: float = 1.0
        act: str = "silu"
        upsample: bool = True

    class ViTLarge(HybridEncoderConfig):
        in_channels: list[int] = [1024, 1024, 1024]
        feat_strides: list[int] | Literal["auto"] = "auto"
        hidden_dim: int = 1024
        use_encoder_idx: list[int] = [2]
        num_encoder_layers: int = 1
        nhead: int = 8
        dim_feedforward: int = 4096
        dropout: float = 0.0
        enc_act: str = "gelu"
        expansion: float = 1.0
        depth_mult: float = 1.0
        act: str = "silu"
        upsample: bool = True

    class ViTGiant(HybridEncoderConfig):
        in_channels: list[int] = [1536, 1536, 1536]
        feat_strides: list[int] | Literal["auto"] = "auto"
        hidden_dim: int = 1536
        use_encoder_idx: list[int] = [2]
        num_encoder_layers: int = 1
        nhead: int = 8
        dim_feedforward: int = 6144
        dropout: float = 0.0
        enc_act: str = "gelu"
        expansion: float = 1.0
        depth_mult: float = 1.0
        act: str = "silu"
        upsample: bool = True


class RTDETRTransformerv2Config(PydanticConfig):
    decoder_name: Literal["rtdetrv2"] = "rtdetrv2"
    feat_channels: list[int]
    feat_strides: list[int] | Literal["auto"]
    hidden_dim: int
    num_levels: int = 3
    num_layers: int
    num_queries: int
    num_denoising: int = 100
    label_noise_ratio: float = 0.5
    box_noise_scale: float = 1.0
    eval_idx: int = -1
    num_points: list[int]
    query_select_method: str = "default"
    dim_feedforward: int

    def resolve_auto(self, patch_size: int | None) -> None:
        patch_size = patch_size or 16
        if self.feat_strides == "auto":
            self.feat_strides = [
                int(patch_size * (2 ** (i - 1))) for i in range(self.num_levels)
            ]


class LTDETRRTDETRTransformerv2Config(ConfigsNamespace):
    class CNNTiny(RTDETRTransformerv2Config):
        feat_channels: list[int] = [384, 384, 384]
        feat_strides: list[int] | Literal["auto"] = "auto"
        hidden_dim: int = 256
        num_layers: int = 6
        num_queries: int = 300
        num_points: list[int] = [4, 4, 4]
        dim_feedforward: int = 1024

    class CNNSmall(RTDETRTransformerv2Config):
        feat_channels: list[int] = [384, 384, 384]
        feat_strides: list[int] | Literal["auto"] = "auto"
        hidden_dim: int = 256
        num_layers: int = 6
        num_queries: int = 300
        num_points: list[int] = [4, 4, 4]
        dim_feedforward: int = 1024

    class CNNBase(RTDETRTransformerv2Config):
        feat_channels: list[int] = [384, 384, 384]
        feat_strides: list[int] | Literal["auto"] = "auto"
        hidden_dim: int = 256
        num_layers: int = 6
        num_queries: int = 300
        num_points: list[int] = [4, 4, 4]
        dim_feedforward: int = 1024

    class CNNLarge(RTDETRTransformerv2Config):
        feat_channels: list[int] = [384, 384, 384]
        feat_strides: list[int] | Literal["auto"] = "auto"
        hidden_dim: int = 256
        num_layers: int = 6
        num_queries: int = 300
        num_points: list[int] = [4, 4, 4]
        dim_feedforward: int = 1024

    class ViTTest(RTDETRTransformerv2Config):
        feat_channels: list[int] = [8, 8, 8]
        feat_strides: list[int] | Literal["auto"] = "auto"
        hidden_dim: int = 8
        num_layers: int = 1
        num_queries: int = 20
        num_points: list[int] = [3, 6, 3]
        dim_feedforward: int = 32

    class ViTTiny(RTDETRTransformerv2Config):
        feat_channels: list[int] = [192, 192, 192]
        feat_strides: list[int] | Literal["auto"] = "auto"
        hidden_dim: int = 192
        num_layers: int = 4
        num_queries: int = 300
        num_points: list[int] = [3, 6, 3]
        dim_feedforward: int = 512

    class ViTTinyPlus(RTDETRTransformerv2Config):
        feat_channels: list[int] = [256, 256, 256]
        feat_strides: list[int] | Literal["auto"] = "auto"
        hidden_dim: int = 256
        num_layers: int = 4
        num_queries: int = 300
        num_points: list[int] = [3, 6, 3]
        dim_feedforward: int = 512

    class ViTSmall(RTDETRTransformerv2Config):
        feat_channels: list[int] = [224, 224, 224]
        feat_strides: list[int] | Literal["auto"] = "auto"
        hidden_dim: int = 224
        num_layers: int = 4
        num_queries: int = 300
        num_points: list[int] = [3, 6, 3]
        dim_feedforward: int = 1792

    class DINOv2ViTSmallNoRegistersLegacy(RTDETRTransformerv2Config):
        feat_channels: list[int] = [384, 384, 384]
        feat_strides: list[int] = [14, 14, 14]
        hidden_dim: int = 256
        num_layers: int = 6
        num_queries: int = 300
        num_points: list[int] = [4, 4, 4]
        dim_feedforward: int = 1024

    class ViTBase(RTDETRTransformerv2Config):
        feat_channels: list[int] = [768, 768, 768]
        feat_strides: list[int] | Literal["auto"] = "auto"
        hidden_dim: int = 768
        num_layers: int = 4
        num_queries: int = 300
        num_points: list[int] = [3, 6, 3]
        dim_feedforward: int = 6144

    class ViTLarge(RTDETRTransformerv2Config):
        feat_channels: list[int] = [1024, 1024, 1024]
        feat_strides: list[int] | Literal["auto"] = "auto"
        hidden_dim: int = 1024
        num_layers: int = 4
        num_queries: int = 300
        num_points: list[int] = [3, 6, 3]
        dim_feedforward: int = 8192

    class ViTGiant(RTDETRTransformerv2Config):
        feat_channels: list[int] = [1536, 1536, 1536]
        feat_strides: list[int] | Literal["auto"] = "auto"
        hidden_dim: int = 1536
        num_layers: int = 4
        num_queries: int = 300
        num_points: list[int] = [3, 6, 3]
        dim_feedforward: int = 12288


class RTDETRTransformerv2OBBConfig(PydanticConfig):
    decoder_name: Literal["rtdetrv2_obb"] = "rtdetrv2_obb"
    feat_channels: list[int]
    feat_strides: list[int] | Literal["auto"]
    hidden_dim: int
    num_levels: int = 3
    num_layers: int
    num_queries: int
    num_denoising: int = 100
    label_noise_ratio: float = 0.5
    box_noise_scale: float = 1.0
    eval_idx: int = -1
    num_points: list[int]
    dim_feedforward: int

    def resolve_auto(self, patch_size: int | None) -> None:
        patch_size = patch_size or 16
        if self.feat_strides == "auto":
            self.feat_strides = [
                int(patch_size * (2 ** (i - 1))) for i in range(self.num_levels)
            ]


class LTDETRRTDETRTransformerv2OBBConfig(ConfigsNamespace):
    class ViTTest(RTDETRTransformerv2OBBConfig):
        feat_channels: list[int] = [8, 8, 8]
        feat_strides: list[int] | Literal["auto"] = "auto"
        hidden_dim: int = 8
        num_layers: int = 2
        num_queries: int = 20
        num_points: list[int] = [4, 4, 4]
        dim_feedforward: int = 32

    class ViTTiny(RTDETRTransformerv2OBBConfig):
        feat_channels: list[int] = [192, 192, 192]
        feat_strides: list[int] | Literal["auto"] = "auto"
        hidden_dim: int = 192
        num_layers: int = 4
        num_queries: int = 300
        num_points: list[int] = [4, 4, 4]
        dim_feedforward: int = 512

    # Same size as the decoder of RiO-DETR-X.
    class ViTSmallPlus(RTDETRTransformerv2OBBConfig):
        feat_channels: list[int] = [384, 384, 384]
        feat_strides: list[int] | Literal["auto"] = "auto"
        hidden_dim: int = 384
        num_layers: int = 4
        num_queries: int = 300
        num_points: list[int] = [4, 4, 4]
        dim_feedforward: int = 2048

    class ViTLarge(RTDETRTransformerv2OBBConfig):
        feat_channels: list[int] = [1024, 1024, 1024]
        feat_strides: list[int] | Literal["auto"] = "auto"
        hidden_dim: int = 1024
        num_layers: int = 4
        num_queries: int = 300
        num_points: list[int] = [4, 4, 4]
        dim_feedforward: int = 8192


class DFINETransformerConfig(PydanticConfig):
    decoder_name: Literal["dfine"] = "dfine"
    feat_channels: list[int]
    feat_strides: list[int] | Literal["auto"]
    hidden_dim: int
    num_levels: int = 3
    num_layers: int
    num_queries: int
    num_denoising: int = 100
    label_noise_ratio: float = 0.5
    box_noise_scale: float = 1.0
    eval_idx: int = -1
    num_points: list[int] = [3, 6, 3]
    query_select_method: str = "default"
    cross_attn_method: str = "default"
    dim_feedforward: int
    reg_max: int = 32
    reg_scale: float
    layer_scale: float = 1.0

    def resolve_auto(self, patch_size: int | None) -> None:
        patch_size = patch_size or 16
        if self.feat_strides == "auto":
            self.feat_strides = [
                int(patch_size * (2 ** (i - 1))) for i in range(self.num_levels)
            ]


class LTDETRDFINETransformerConfig(ConfigsNamespace):
    class CNNTiny(DFINETransformerConfig):
        feat_channels: list[int] = [384, 384, 384]
        feat_strides: list[int] = [8, 16, 32]
        hidden_dim: int = 256
        num_layers: int = 3
        num_queries: int = 300
        dim_feedforward: int = 2048
        reg_scale: float = 4.0

    class CNNSmall(DFINETransformerConfig):
        feat_channels: list[int] = [384, 384, 384]
        feat_strides: list[int] = [8, 16, 32]
        hidden_dim: int = 256
        num_layers: int = 3
        num_queries: int = 300
        dim_feedforward: int = 2048
        reg_scale: float = 4.0

    class CNNBase(DFINETransformerConfig):
        feat_channels: list[int] = [384, 384, 384]
        feat_strides: list[int] = [8, 16, 32]
        hidden_dim: int = 256
        num_layers: int = 4
        num_queries: int = 300
        dim_feedforward: int = 2048
        reg_scale: float = 4.0

    class CNNLarge(DFINETransformerConfig):
        feat_channels: list[int] = [384, 384, 384]
        feat_strides: list[int] = [8, 16, 32]
        hidden_dim: int = 256
        num_layers: int = 6
        num_queries: int = 300
        dim_feedforward: int = 2048
        reg_scale: float = 8.0

    class ViTTest(DFINETransformerConfig):
        feat_channels: list[int] = [8, 8, 8]
        feat_strides: list[int] | Literal["auto"] = "auto"
        hidden_dim: int = 8
        num_layers: int = 1
        num_queries: int = 20
        dim_feedforward: int = 32
        reg_scale: float = 4.0

    class ViTTiny(DFINETransformerConfig):
        feat_channels: list[int] = [192, 192, 192]
        feat_strides: list[int] | Literal["auto"] = "auto"
        hidden_dim: int = 192
        num_layers: int = 4
        num_queries: int = 300
        dim_feedforward: int = 512
        reg_scale: float = 4.0

    class ViTTinyPlus(DFINETransformerConfig):
        feat_channels: list[int] = [256, 256, 256]
        feat_strides: list[int] | Literal["auto"] = "auto"
        hidden_dim: int = 256
        num_layers: int = 4
        num_queries: int = 300
        dim_feedforward: int = 512
        reg_scale: float = 4.0

    class ViTSmall(DFINETransformerConfig):
        feat_channels: list[int] = [224, 224, 224]
        feat_strides: list[int] | Literal["auto"] = "auto"
        hidden_dim: int = 224
        num_layers: int = 4
        num_queries: int = 300
        dim_feedforward: int = 1792
        reg_scale: float = 4.0

    class ViTBase(DFINETransformerConfig):
        feat_channels: list[int] = [768, 768, 768]
        feat_strides: list[int] | Literal["auto"] = "auto"
        hidden_dim: int = 768
        num_layers: int = 4
        num_queries: int = 300
        dim_feedforward: int = 6144
        reg_scale: float = 4.0

    class ViTLarge(DFINETransformerConfig):
        feat_channels: list[int] = [1024, 1024, 1024]
        feat_strides: list[int] | Literal["auto"] = "auto"
        hidden_dim: int = 1024
        num_layers: int = 4
        num_queries: int = 300
        dim_feedforward: int = 8192
        reg_scale: float = 4.0

    class ViTGiant(DFINETransformerConfig):
        feat_channels: list[int] = [1536, 1536, 1536]
        feat_strides: list[int] | Literal["auto"] = "auto"
        hidden_dim: int = 1536
        num_layers: int = 4
        num_queries: int = 300
        dim_feedforward: int = 12288
        reg_scale: float = 4.0


class PoseTransformerConfig(PydanticConfig):
    decoder_name: Literal["pose"] = "pose"
    feat_strides: list[int] | Literal["auto"] = "auto"
    hidden_dim: int
    num_levels: int = 3
    num_layers: int
    num_queries: int = 60
    num_points: int = 4
    nhead: int = 8
    dim_feedforward: int
    reg_max: int = 32
    reg_scale: float = 4.0

    def resolve_auto(self, patch_size: int | None) -> None:
        patch_size = patch_size or 16
        if self.feat_strides == "auto":
            self.feat_strides = [
                int(patch_size * (2 ** (i - 1))) for i in range(self.num_levels)
            ]


class LTDETRPoseTransformerConfig(ConfigsNamespace):
    class ViTTest(PoseTransformerConfig):
        hidden_dim: int = 8
        num_layers: int = 2
        dim_feedforward: int = 32

    class ViTTiny(PoseTransformerConfig):
        hidden_dim: int = 192
        num_layers: int = 3
        dim_feedforward: int = 512

    class ViTTinyPlus(PoseTransformerConfig):
        hidden_dim: int = 256
        num_layers: int = 4
        dim_feedforward: int = 512

    class ViTSmall(PoseTransformerConfig):
        hidden_dim: int = 256
        num_layers: int = 4
        dim_feedforward: int = 1024

    class ViTSmallPlus(PoseTransformerConfig):
        hidden_dim: int = 256
        num_layers: int = 4
        dim_feedforward: int = 2048


class CNNBackboneWrapperConfig(PydanticConfig):
    finetune: bool = True

    def resolve_auto(self, patch_size: int | None) -> None:
        """CNNs don't have a patch size, so this will fail."""
        if patch_size is not None:
            raise ValueError(
                "CNNBackboneWrapperConfig does not support patch_size, "
                "but a patch_size was provided. Patch sizes are only "
                "relevant for ViT backbones."
            )


class ECViTBackboneWrapperConfig(PydanticConfig):
    finetune: bool = True

    def resolve_auto(self, patch_size: int | None) -> None:
        if patch_size is not None and patch_size != 16:
            raise ValueError(
                "ECViT (EdgeCrafter) backbones only support patch_size=16, "
                f"but got patch_size={patch_size}."
            )


class RTDETRBackboneWrapperConfig(PydanticConfig):
    interaction_indexes: list[int]
    finetune: bool
    use_sta: bool
    conv_inplane: int | Literal["auto"] = "auto"
    conv_inplane_factor: int
    hidden_dim: int
    project_features: bool
    resize_features: bool

    def resolve_auto(self, patch_size: int | None) -> None:
        patch_size = patch_size or 16
        if self.conv_inplane == "auto":
            self.conv_inplane = self.conv_inplane_factor * patch_size


class LTDETRRTDETRBackboneWrapperConfig(ConfigsNamespace):
    class ViTTiny(RTDETRBackboneWrapperConfig):
        interaction_indexes: list[int] = [3, 7, 11]
        finetune: bool = True
        use_sta: bool = True
        conv_inplane_factor: int = 1
        hidden_dim: int = 192
        project_features: bool = True
        resize_features: bool = True

    class ViTTinyPlus(RTDETRBackboneWrapperConfig):
        interaction_indexes: list[int] = [3, 7, 11]
        finetune: bool = True
        use_sta: bool = True
        conv_inplane_factor: int = 1
        hidden_dim: int = 256
        project_features: bool = True
        resize_features: bool = True

    class ViTSmall(RTDETRBackboneWrapperConfig):
        interaction_indexes: list[int] = [5, 8, 11]
        finetune: bool = True
        use_sta: bool = True
        conv_inplane_factor: int = 2
        hidden_dim: int = 224
        project_features: bool = True
        resize_features: bool = True

    class ViTSmallPlusOBB(RTDETRBackboneWrapperConfig):
        interaction_indexes: list[int] = [5, 8, 11]
        finetune: bool = True
        use_sta: bool = True
        conv_inplane_factor: int = 2
        hidden_dim: int = 384
        project_features: bool = True
        resize_features: bool = True

    class ViTBase(RTDETRBackboneWrapperConfig):
        interaction_indexes: list[int] = [5, 8, 11]
        finetune: bool = True
        use_sta: bool = True
        conv_inplane_factor: int = 4
        hidden_dim: int = 768
        project_features: bool = True
        resize_features: bool = True

    class ViTLarge(RTDETRBackboneWrapperConfig):
        interaction_indexes: list[int] = [11, 17, 23]
        finetune: bool = True
        use_sta: bool = True
        conv_inplane_factor: int = 4
        hidden_dim: int = 1024
        project_features: bool = True
        resize_features: bool = True

    class ViTGiant(RTDETRBackboneWrapperConfig):
        interaction_indexes: list[int] = [19, 29, 39]
        finetune: bool = True
        use_sta: bool = True
        conv_inplane_factor: int = 4
        hidden_dim: int = 1536
        project_features: bool = True
        resize_features: bool = True


class LTDETRRTDETRNoSTABackboneWrapperConfig(ConfigsNamespace):
    class ViTTest(RTDETRBackboneWrapperConfig):
        interaction_indexes: list[int] = [0, 1, 2]
        finetune: bool = True
        use_sta: bool = False
        conv_inplane_factor: int = 2
        hidden_dim: int = 8
        project_features: bool = True
        resize_features: bool = True

    class ViTTiny(RTDETRBackboneWrapperConfig):
        interaction_indexes: list[int] = [3, 7, 11]
        finetune: bool = True
        use_sta: bool = False
        conv_inplane_factor: int = 1
        hidden_dim: int = 192
        project_features: bool = True
        resize_features: bool = True

    class ViTTinyPlus(RTDETRBackboneWrapperConfig):
        interaction_indexes: list[int] = [3, 7, 11]
        finetune: bool = True
        use_sta: bool = False
        conv_inplane_factor: int = 1
        hidden_dim: int = 256
        project_features: bool = True
        resize_features: bool = True

    class ViTSmall(RTDETRBackboneWrapperConfig):
        interaction_indexes: list[int] = [5, 8, 11]
        finetune: bool = True
        use_sta: bool = False
        conv_inplane_factor: int = 2
        hidden_dim: int = 224
        project_features: bool = True
        resize_features: bool = True

    class DINOv2ViTSmallNoRegistersLegacy(RTDETRBackboneWrapperConfig):
        interaction_indexes: list[int] = [5, 8, 11]
        finetune: bool = True
        use_sta: bool = False
        conv_inplane_factor: int = 2
        hidden_dim: int = 384
        project_features: bool = False
        resize_features: bool = False

    class ViTBase(RTDETRBackboneWrapperConfig):
        interaction_indexes: list[int] = [5, 8, 11]
        finetune: bool = True
        use_sta: bool = False
        conv_inplane_factor: int = 4
        hidden_dim: int = 768
        project_features: bool = True
        resize_features: bool = True

    class ViTLarge(RTDETRBackboneWrapperConfig):
        interaction_indexes: list[int] = [11, 17, 23]
        finetune: bool = True
        use_sta: bool = False
        conv_inplane_factor: int = 4
        hidden_dim: int = 1024
        project_features: bool = True
        resize_features: bool = True

    class ViTGiant(RTDETRBackboneWrapperConfig):
        interaction_indexes: list[int] = [19, 29, 39]
        finetune: bool = True
        use_sta: bool = False
        conv_inplane_factor: int = 4
        hidden_dim: int = 1536
        project_features: bool = True
        resize_features: bool = True


class RTDETRPostProcessorConfig(PydanticConfig):
    num_top_queries: int


class LTDETRPostProcessorConfig(ConfigsNamespace):
    class Generic(RTDETRPostProcessorConfig):
        num_top_queries: int = 300

    class ViTTest(RTDETRPostProcessorConfig):
        num_top_queries: int = 20

    class Pose(RTDETRPostProcessorConfig):
        num_top_queries: int = 60


class LTDETRConfig(PydanticConfig):
    version: Literal["v1", "v2"]
    backbone_name: str  # full "package/backbone" string, e.g. "dinov3/vits16"
    hybrid_encoder: HybridEncoderConfig
    transformer: Annotated[
        RTDETRTransformerv2Config
        | RTDETRTransformerv2OBBConfig
        | DFINETransformerConfig
        | PoseTransformerConfig,
        Field(discriminator="decoder_name"),
    ]
    rtdetr_postprocessor: RTDETRPostProcessorConfig
    backbone_wrapper: (
        RTDETRBackboneWrapperConfig
        | CNNBackboneWrapperConfig
        | ECViTBackboneWrapperConfig
    )
    backbone_args: dict[str, Any]

    def resolve_auto(self, patch_size: int | None) -> None:
        self.backbone_wrapper.resolve_auto(patch_size=patch_size)
        self.hybrid_encoder.resolve_auto(patch_size=patch_size)
        self.transformer.resolve_auto(patch_size=patch_size)

    def model_input_spec(
        self,
        *,
        image_size: tuple[int, int],
        input_channels: int,
    ) -> ModelInputSpec:
        check_model_input_spec_requirements()
        from torch.export import Dim

        return ModelInputSpec(
            input_specs={
                "images": TensorSpec(
                    shape=(
                        input_channels,
                        image_size[0],
                        image_size[1],
                    ),
                    dtype=torch.float32,
                    is_batched=True,
                )
            },
            input_dynamic_shapes={
                "images": (
                    # Batch dim has to stay within int32 range on the entire tracing,
                    # which is sometimes larger than the number here.
                    Dim("batch_size", min=1, max=128),
                    Dim.STATIC,
                    Dim.STATIC,
                    Dim.STATIC,
                )
            },
        )

    @abstractmethod
    def tensorrt_export_policy(
        self, *, precision: Literal["fp32", "fp16"]
    ) -> TensorRTExportPolicy: ...

    def openvino_export_policy(self) -> OpenVINOExportPolicy:
        if self.backbone_name.startswith("dinov2/"):
            return OpenVINOExportPolicy(
                int8_float_modules=("encoder", "decoder"), int8_accurate=False
            )
        if self.backbone_name.startswith("dinov3/") and "vit" in self.backbone_name:
            return OpenVINOExportPolicy(
                int8_float_modules=(
                    # The query and key values of the first blocks are too large for
                    # int8.
                    "backbone._model_wrapper._model.blocks.0.attn",
                    "backbone._model_wrapper._model.blocks.1.attn",
                    # The deformable cross-attention computes sampling locations.
                    "decoder.decoder.layers.*.cross_attn",
                )
            )
        return OpenVINOExportPolicy()

    def tensorrt_int8_policy(self) -> TensorRTInt8Policy:
        if self.backbone_name.startswith("dinov2/"):
            return TensorRTInt8Policy(
                float_modules=("encoder", "decoder"), smooth_quant=True, accurate=False
            )
        if self.backbone_name.startswith("edgecrafter/"):
            return TensorRTInt8Policy(
                float_modules=("decoder.*_head",), smooth_quant=True
            )
        if self.backbone_name.startswith("dinov3/") and "vit" in self.backbone_name:
            return TensorRTInt8Policy(
                float_modules=(
                    "backbone._model_wrapper._model.blocks.0",
                    "backbone._model_wrapper._model.blocks.1",
                    "decoder",
                ),
                smooth_quant=True,
            )
        return TensorRTInt8Policy(float_modules=("decoder",))


class LTDETRBaseConfig(ConfigsNamespace):
    class CNNLarge(LTDETRConfig):
        hybrid_encoder: HybridEncoderConfig = Field(
            default_factory=LTDETRHybridEncoderConfig.CNNLarge
        )
        rtdetr_postprocessor: RTDETRPostProcessorConfig = Field(
            default_factory=LTDETRPostProcessorConfig.Generic
        )
        backbone_wrapper: CNNBackboneWrapperConfig = Field(
            default_factory=CNNBackboneWrapperConfig
        )

        def tensorrt_export_policy(
            self, *, precision: Literal["fp32", "fp16"]
        ) -> TensorRTExportPolicy:
            return TensorRTExportPolicy(
                strongly_typed=False, fp32_attention_scores=False
            )

    class CNNBase(LTDETRConfig):
        hybrid_encoder: HybridEncoderConfig = Field(
            default_factory=LTDETRHybridEncoderConfig.CNNBase
        )
        rtdetr_postprocessor: RTDETRPostProcessorConfig = Field(
            default_factory=LTDETRPostProcessorConfig.Generic
        )
        backbone_wrapper: CNNBackboneWrapperConfig = Field(
            default_factory=CNNBackboneWrapperConfig
        )

        def tensorrt_export_policy(
            self, *, precision: Literal["fp32", "fp16"]
        ) -> TensorRTExportPolicy:
            return TensorRTExportPolicy(
                strongly_typed=False, fp32_attention_scores=False
            )

    class CNNSmall(LTDETRConfig):
        hybrid_encoder: HybridEncoderConfig = Field(
            default_factory=LTDETRHybridEncoderConfig.CNNSmall
        )
        rtdetr_postprocessor: RTDETRPostProcessorConfig = Field(
            default_factory=LTDETRPostProcessorConfig.Generic
        )
        backbone_wrapper: CNNBackboneWrapperConfig = Field(
            default_factory=CNNBackboneWrapperConfig
        )

        def tensorrt_export_policy(
            self, *, precision: Literal["fp32", "fp16"]
        ) -> TensorRTExportPolicy:
            return TensorRTExportPolicy(
                strongly_typed=False, fp32_attention_scores=False
            )

    class CNNTiny(LTDETRConfig):
        hybrid_encoder: HybridEncoderConfig = Field(
            default_factory=LTDETRHybridEncoderConfig.CNNTiny
        )
        rtdetr_postprocessor: RTDETRPostProcessorConfig = Field(
            default_factory=LTDETRPostProcessorConfig.Generic
        )
        backbone_wrapper: CNNBackboneWrapperConfig = Field(
            default_factory=CNNBackboneWrapperConfig
        )

        def tensorrt_export_policy(
            self, *, precision: Literal["fp32", "fp16"]
        ) -> TensorRTExportPolicy:
            return TensorRTExportPolicy(
                strongly_typed=False, fp32_attention_scores=False
            )

    class ViTTest(LTDETRConfig):
        hybrid_encoder: HybridEncoderConfig = Field(
            default_factory=LTDETRHybridEncoderConfig.ViTTest
        )
        rtdetr_postprocessor: RTDETRPostProcessorConfig = Field(
            default_factory=LTDETRPostProcessorConfig.ViTTest
        )

        def tensorrt_export_policy(
            self, *, precision: Literal["fp32", "fp16"]
        ) -> TensorRTExportPolicy:
            return TensorRTExportPolicy(
                strongly_typed=False, fp32_attention_scores=False
            )

    class ViTTiny(LTDETRConfig):
        hybrid_encoder: HybridEncoderConfig = Field(
            default_factory=LTDETRHybridEncoderConfig.ViTTiny
        )
        rtdetr_postprocessor: RTDETRPostProcessorConfig = Field(
            default_factory=LTDETRPostProcessorConfig.Generic
        )

        def tensorrt_export_policy(
            self, *, precision: Literal["fp32", "fp16"]
        ) -> TensorRTExportPolicy:
            return TensorRTExportPolicy(
                strongly_typed=False, fp32_attention_scores=False
            )

    class ViTTinyPlus(LTDETRConfig):
        hybrid_encoder: HybridEncoderConfig = Field(
            default_factory=LTDETRHybridEncoderConfig.ViTTinyPlus
        )
        rtdetr_postprocessor: RTDETRPostProcessorConfig = Field(
            default_factory=LTDETRPostProcessorConfig.Generic
        )

        def tensorrt_export_policy(
            self, *, precision: Literal["fp32", "fp16"]
        ) -> TensorRTExportPolicy:
            return TensorRTExportPolicy(
                strongly_typed=False, fp32_attention_scores=False
            )

    class ViTSmall(LTDETRConfig):
        hybrid_encoder: HybridEncoderConfig = Field(
            default_factory=LTDETRHybridEncoderConfig.ViTSmall
        )
        rtdetr_postprocessor: RTDETRPostProcessorConfig = Field(
            default_factory=LTDETRPostProcessorConfig.Generic
        )

    class ViTSmallPlusOBB(LTDETRConfig):
        hybrid_encoder: HybridEncoderConfig = Field(
            default_factory=LTDETRHybridEncoderConfig.ViTSmallPlusOBB
        )
        rtdetr_postprocessor: RTDETRPostProcessorConfig = Field(
            default_factory=LTDETRPostProcessorConfig.Generic
        )

        def tensorrt_export_policy(
            self, *, precision: Literal["fp32", "fp16"]
        ) -> TensorRTExportPolicy:
            # DINOv3 ViT-S overflows in FP16 attention. A strongly-typed network
            # keeps the FP32 attention scores from the ONNX export.
            return TensorRTExportPolicy(
                strongly_typed=precision == "fp16", fp32_attention_scores=False
            )

    class DINOv2ViTSmallNoRegistersLegacy(LTDETRConfig):
        hybrid_encoder: HybridEncoderConfig = Field(
            default_factory=LTDETRHybridEncoderConfig.DINOv2ViTSmallNoRegistersLegacy
        )
        rtdetr_postprocessor: RTDETRPostProcessorConfig = Field(
            default_factory=LTDETRPostProcessorConfig.Generic
        )

        def tensorrt_export_policy(
            self, *, precision: Literal["fp32", "fp16"]
        ) -> TensorRTExportPolicy:
            return TensorRTExportPolicy(
                strongly_typed=False, fp32_attention_scores=False
            )

    class ViTBase(LTDETRConfig):
        hybrid_encoder: HybridEncoderConfig = Field(
            default_factory=LTDETRHybridEncoderConfig.ViTBase
        )
        rtdetr_postprocessor: RTDETRPostProcessorConfig = Field(
            default_factory=LTDETRPostProcessorConfig.Generic
        )

        def tensorrt_export_policy(
            self, *, precision: Literal["fp32", "fp16"]
        ) -> TensorRTExportPolicy:
            return TensorRTExportPolicy(
                strongly_typed=False, fp32_attention_scores=False
            )

    class ViTLarge(LTDETRConfig):
        hybrid_encoder: HybridEncoderConfig = Field(
            default_factory=LTDETRHybridEncoderConfig.ViTLarge
        )
        rtdetr_postprocessor: RTDETRPostProcessorConfig = Field(
            default_factory=LTDETRPostProcessorConfig.Generic
        )

        def tensorrt_export_policy(
            self, *, precision: Literal["fp32", "fp16"]
        ) -> TensorRTExportPolicy:
            return TensorRTExportPolicy(
                strongly_typed=False, fp32_attention_scores=False
            )

    class ViTGiant(LTDETRConfig):
        hybrid_encoder: HybridEncoderConfig = Field(
            default_factory=LTDETRHybridEncoderConfig.ViTGiant
        )
        rtdetr_postprocessor: RTDETRPostProcessorConfig = Field(
            default_factory=LTDETRPostProcessorConfig.Generic
        )

        def tensorrt_export_policy(
            self, *, precision: Literal["fp32", "fp16"]
        ) -> TensorRTExportPolicy:
            return TensorRTExportPolicy(
                strongly_typed=False, fp32_attention_scores=False
            )
