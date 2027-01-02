#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

import logging
from types import MethodType
from typing import Any, Sequence, cast

import torch.utils.checkpoint
from torch import Tensor
from torch.nn import AdaptiveAvgPool2d, Module

try:
    from rfdetr.detr import RFDETR
except ImportError:
    pass


from lightly_train._models.model_wrapper import (
    ArchitectureInfo,
    ArchitectureInfoGettable,
    ForwardFeaturesOutput,
    ForwardPoolOutput,
    MultiScaleFeatureViT,
)

logger = logging.getLogger(__name__)


def load_state_dict(rfdetr_model: Any, *args: Any, **kwargs: Any) -> Any:
    return rfdetr_model.model.model.load_state_dict(*args, **kwargs)


def state_dict(rfdetr_model: Any, *args: Any, **kwargs: Any) -> Any:
    return rfdetr_model.model.model.state_dict(*args, **kwargs)


class RFDETRModelWrapper(Module, MultiScaleFeatureViT, ArchitectureInfoGettable):
    def __init__(self, model: RFDETR) -> None:
        super().__init__()
        from rfdetr.models.backbone import Backbone
        from rfdetr.models.backbone.dinov2 import DinoV2

        assert isinstance(model, RFDETR)

        # Bind load_state_dict and state_dict methods to the model wrapper since
        # RFDETR is not a subclass of nn.Module.
        assert isinstance(model.model.model, Module)

        model.load_state_dict = MethodType(load_state_dict, model)  # type: ignore
        model.state_dict = MethodType(state_dict, model)  # type: ignore

        # Extract the DINOv2 backbone from the RFDETR model.
        backbone_list = cast(Any, model.model.model.backbone)
        backbone = backbone_list[0]
        assert isinstance(backbone, Backbone)

        encoder = backbone.encoder
        assert isinstance(encoder, DinoV2)

        feature_dim = encoder._out_feature_channels[-1]
        assert isinstance(feature_dim, int)

        self._model: list[RFDETR] = [model]
        # Set model to training mode. This is necessary for RFDETR pretrained
        # models as the DINOv2 backbone is in eval mode by default.
        self._encoder = encoder.train()
        self._feature_dim = feature_dim
        self._pool = AdaptiveAvgPool2d((1, 1))

    def feature_dim(self) -> int:
        return self._feature_dim

    def forward_features(self, x: Tensor) -> ForwardFeaturesOutput:
        """We use the last output of different stages of the DINOv2 encoder as the output feature."""
        return {"features": self._encoder(x)[-1]}

    def forward_pool(self, x: ForwardFeaturesOutput) -> ForwardPoolOutput:
        return {"pooled_features": self._pool(x["features"])}

    def get_model(self) -> RFDETR:
        return self._model[0]

    def architecture_info(self) -> ArchitectureInfo:
        return {"model_type": "transformer", "norm_type": "layernorm"}

    def patch_size(self) -> int:
        return int(self._encoder.patch_size)

    def multiscale_feature_dims(self) -> list[int]:
        # All transformer blocks of the DINOv2 backbone have the same feature dimension.
        backbone = self._get_multiscale_backbone()
        return [self._feature_dim] * int(backbone.config.num_hidden_layers)

    def forward_multiscale_features(
        self, x: Tensor, layer_indices: Sequence[int]
    ) -> list[ForwardFeaturesOutput]:
        backbone = self._get_multiscale_backbone()
        num_layers = int(backbone.config.num_hidden_layers)
        _validate_layer_indices(layer_indices=layer_indices, num_layers=num_layers)
        if not layer_indices:
            return []
        features = _forward_multiscale_features(
            encoder=self._encoder,
            backbone=backbone,
            x=x,
            layer_indices=layer_indices,
        )
        return [{"features": features[index]} for index in layer_indices]

    def _get_multiscale_backbone(self) -> Any:
        """Returns the DINOv2 backbone if it supports multi-scale features.

        Raises:
            ValueError:
                If the RF-DETR model does not use a windowed DINOv2 backbone or if the
                backbone does not produce normalized NCHW feature maps.
        """
        from rfdetr.models.backbone.dinov2_with_windowed_attn import (
            WindowedDinov2WithRegistersBackbone,
        )

        backbone = self._encoder.encoder
        if not isinstance(backbone, WindowedDinov2WithRegistersBackbone):
            raise ValueError(
                "Multi-scale features are only supported for RF-DETR models with a "
                "windowed DINOv2 backbone, but got "
                f"'{type(backbone).__name__}'."
            )
        if not (
            backbone.config.apply_layernorm and backbone.config.reshape_hidden_states
        ):
            raise ValueError(
                "Multi-scale features require a DINOv2 backbone that applies "
                "layernorm and reshapes the hidden states to feature maps, but got "
                "apply_layernorm="
                f"{backbone.config.apply_layernorm} and reshape_hidden_states="
                f"{backbone.config.reshape_hidden_states}."
            )
        return backbone


def _forward_multiscale_features(
    encoder: Any,
    backbone: Any,
    x: Tensor,
    layer_indices: Sequence[int],
) -> dict[int, Tensor]:
    """Returns the normalized NCHW feature map after each requested transformer block.

    Layer index ``i`` refers to the output of transformer block ``i``, matching the
    indexing of ``get_intermediate_layers`` of the DINOv2 and DINOv3 wrappers. The
    feature maps are normalized and reshaped like the feature maps returned by the
    RF-DETR DINOv2 encoder.

    Args:
        encoder:
            The RF-DETR DINOv2 encoder.
        backbone:
            The windowed DINOv2 backbone of the encoder.
        x:
            Inputs with shape (B, C_in, H_in, W_in).
        layer_indices:
            Indices of the transformer blocks to extract features from.

    Returns:
        Dict mapping each requested block index to its feature map with shape
        (B, feature_dim, H_out, W_out).

    Raises:
        ValueError:
            If the input spatial dimensions are not divisible by
            ``patch_size * num_windows``.
    """
    block_size = int(encoder.patch_size) * int(encoder.num_windows)
    if x.shape[-2] % block_size != 0 or x.shape[-1] % block_size != 0:
        raise ValueError(
            f"Input spatial dimensions must be divisible by patch_size * num_windows "
            f"= {block_size}, but got input shape {tuple(x.shape)}."
        )

    config = backbone.config
    window_block_indexes = set(config.window_block_indexes)
    wanted = set(layer_indices)
    max_index = max(wanted)
    layer_encoder = backbone.encoder
    hidden_states = backbone.embeddings(x)
    features: dict[int, Tensor] = {}
    for index, layer in enumerate(layer_encoder.layer):
        if index > max_index:
            break
        run_full_attention = index not in window_block_indexes
        if layer_encoder.gradient_checkpointing and backbone.training:
            checkpoint_fn = getattr(layer_encoder, "_gradient_checkpointing_func", None)
            if checkpoint_fn is None:
                hidden_states = torch.utils.checkpoint.checkpoint(
                    layer.__call__,
                    hidden_states,
                    None,
                    False,
                    run_full_attention,
                    use_reentrant=False,
                )[0]
            else:
                hidden_states = checkpoint_fn(
                    layer.__call__,
                    hidden_states,
                    None,
                    False,
                    run_full_attention,
                )[0]
        else:
            hidden_states = layer(hidden_states, None, False, run_full_attention)[0]
        if index in wanted:
            features[index] = _hidden_states_to_feature_map(
                backbone=backbone, hidden_states=hidden_states, pixel_values=x
            )
    return features


def _hidden_states_to_feature_map(
    backbone: Any, hidden_states: Tensor, pixel_values: Tensor
) -> Tensor:
    """Normalizes and reshapes token states to NCHW feature maps.

    Mirrors the feature map post-processing of the RF-DETR windowed DINOv2 backbone.
    """
    hidden_states = cast(Tensor, backbone.layernorm(hidden_states))
    # Remove the class token and the register tokens.
    hidden_states = hidden_states[:, int(backbone.num_register_tokens) + 1 :]
    batch_size, _, height, width = pixel_values.shape
    patch_size = int(backbone.config.patch_size)
    num_h_patches = height // patch_size
    num_w_patches = width // patch_size
    num_windows = int(backbone.config.num_windows)
    if num_windows > 1:
        num_windows_squared = num_windows**2
        num_window_tokens, num_tokens, channels = hidden_states.shape
        num_h_patches_per_window = num_h_patches // num_windows
        num_w_patches_per_window = num_w_patches // num_windows
        hidden_states = hidden_states.reshape(
            num_window_tokens // num_windows_squared,
            num_windows_squared * num_tokens,
            channels,
        )
        hidden_states = hidden_states.reshape(
            (num_window_tokens // num_windows_squared) * num_windows,
            num_windows,
            num_h_patches_per_window,
            num_w_patches_per_window,
            channels,
        )
        hidden_states = hidden_states.permute(0, 2, 1, 3, 4)
    hidden_states = hidden_states.reshape(batch_size, num_h_patches, num_w_patches, -1)
    return hidden_states.permute(0, 3, 1, 2).contiguous()


def _validate_layer_indices(layer_indices: Sequence[int], num_layers: int) -> None:
    """Makes sure that all layer indices are within the valid range.

    Args:
        layer_indices:
            Indices of the transformer blocks to extract features from.
        num_layers:
            Total number of transformer blocks in the model.

    Raises:
        ValueError:
            If any index is not in the range ``[0, num_layers)``.
    """
    for layer_index in layer_indices:
        if not 0 <= layer_index < num_layers:
            raise ValueError(
                f"Layer index {layer_index} is out of range, it must be in "
                f"[0, {num_layers - 1}]."
            )
