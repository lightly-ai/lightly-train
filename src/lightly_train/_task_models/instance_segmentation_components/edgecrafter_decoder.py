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
# - Added a deploy-only deferred mask path (``convert_to_deploy`` sets
#   ``_deploy_masks``) that emits the mask-head operands instead of the full
#   mask tensor; training and validation keep the materialized-mask path so the
#   mask-aware matcher and mask losses still receive per-query masks.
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

        # The deferred-einsum mask path is deploy-only. Training and validation
        # both run ``_forward_train`` (validation in eval mode) and need
        # materialized ``pred_masks`` for the mask-aware matcher and the mask
        # losses; gating on ``self.training`` would wrongly drop masks during
        # validation. ``TaskModel.deploy()`` flips this via ``convert_to_deploy``.
        self._deploy_masks = False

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

    def convert_to_deploy(self) -> None:
        # Invoked by ``TaskModel.deploy()`` (ONNX/TensorRT export and inference).
        # Enables the deferred-einsum mask path; training/validation keep the
        # materialized-mask path.
        super().convert_to_deploy()  # type: ignore[no-untyped-call]
        self._deploy_masks = True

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

        if self._deploy_masks:
            # Deploy only: defer the mask einsum to the postprocessor so it can
            # gather the selected queries (a small (B, Q, C) gather) instead of
            # gathering the full (B, Q, Hm, Wm) mask tensor. Produces identical
            # masks because the per-query einsum commutes with the query gather.
            # Training and validation keep the materialized-mask path below so
            # the matcher and criterion still see ``pred_masks``.
            mask_spatial, mask_query = self.mask_head.forward_deploy(
                spatial_feat, decoded.query_states[-1]
            )
            return {
                "pred_logits": decoded.logits[-1],
                "pred_boxes": decoded.bboxes[-1],
                "pred_mask_spatial": mask_spatial,
                "pred_mask_query": mask_query,
                "pred_mask_bias": self.mask_head.bias,
            }

        masks = torch.stack(
            self.mask_head(
                spatial_features=spatial_feat,
                query_features=list(decoded.query_states.unbind(0)),
            )
        )
        return self._create_outputs(decoded, layer_outputs={"pred_masks": masks})
