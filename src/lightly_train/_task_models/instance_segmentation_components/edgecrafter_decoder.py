#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
"""
EdgeCrafter: Compact ViTs for Edge Dense Prediction via Task-Specialized Distillation
Copyright (c) 2026 The EdgeCrafter Authors. All Rights Reserved.
---------------------------------------------------------------------------------
Modified from D-FINE (https://github.com/Peterande/D-FINE/)
Copyright (c) 2024 D-FINE Authors. All Rights Reserved.
---------------------------------------------------------------------------------
Modified from RT-DETR (https://github.com/lyuwenyu/RT-DETR)
Copyright (c) 2023 lyuwenyu. All Rights Reserved.
"""

# Modifications Copyright 2026 Lightly AG:
# - Added EdgeCrafter instance segmentation mask output support.
# - Kept encoder auxiliary outputs box/class-only (matching EdgeCrafter, whose
#   ``enc_aux_outputs`` carry no masks).
from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from lightly_train._task_models.instance_segmentation_components.edgecrafter_head import (
    EdgeCrafterInstanceSegmentationHead,
)
from lightly_train._task_models.object_detection_components.denoising import (
    DenoisingQueries,
)
from lightly_train._task_models.object_detection_components.dfine_decoder import (
    DFINETransformer,
)

__all__ = ["ECSegTransformer"]


class ECSegTransformer(DFINETransformer):
    """D-FINE transformer that adds per-query instance mask logits."""

    def __init__(
        self,
        *args: Any,
        mask_bottleneck_ratio: int | None = 1,
        mask_downsample_ratio: int = 4,
        mask_layer_scale_init_value: float = 0.0,
        eval_spatial_size: tuple[int, int],
        **kwargs: Any,
    ) -> None:
        kwargs["eval_spatial_size"] = eval_spatial_size
        super().__init__(*args, **kwargs)  # type: ignore[no-untyped-call]

        # The mask head consumes one decoder query state per block. The decoder
        # can only emit ``hidden_dim``-width query states; wider post-``eval_idx``
        # layers (``layer_scale > 1`` with ``eval_idx < num_layers - 1``) are
        # interpolated to a scaled width the mask head cannot consume, which
        # would leave masks misaligned with the per-layer box/logit outputs, so
        # that configuration is unsupported.
        if (
            self.decoder.layer_scale > 1
            and self.decoder.eval_idx != self.decoder.num_layers - 1
        ):
            raise ValueError(
                "EdgeCrafter instance segmentation does not support decoders "
                "with wider post-eval_idx layers (layer_scale > 1 and "
                "eval_idx < num_layers - 1)."
            )

        self.mask_head = EdgeCrafterInstanceSegmentationHead(
            in_dim=self.hidden_dim,
            # One block per decoder layer. With the unsupported wide-layer config
            # rejected above, this equals the number of query states the decoder
            # emits: ``num_layers`` when ``layer_scale == 1``, and ``eval_idx + 1
            # == num_layers`` when ``layer_scale > 1``.
            num_blocks=len(self.decoder.layers),
            bottleneck_ratio=mask_bottleneck_ratio,
            downsample_ratio=mask_downsample_ratio,
            image_size=eval_spatial_size,
            layer_scale_init_value=mask_layer_scale_init_value,
        )

    def forward(
        self, feats: list[Tensor], denoising: DenoisingQueries | None = None
    ) -> dict[str, Any]:
        proj_feats = self._get_projected_feats(feats)
        # The projected features have the channel count expected by the mask head.
        spatial_feat = proj_feats[0]
        decoded = self._decode(
            proj_feats, denoising=denoising, return_query_states=True
        )
        assert decoded.query_states is not None

        masks = torch.stack(
            self.mask_head(
                spatial_features=spatial_feat,
                query_features=list(decoded.query_states.unbind(0)),
            )
        )
        return self._create_outputs(decoded, layer_outputs={"pred_masks": masks})
