#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
"""
EdgeCrafter: Compact ViTs for Edge Dense Prediction via Task-Specialized Distillation
Copyright (c) 2026 The EdgeCrafter Authors. All Rights Reserved.
---------------------------------------------------------------------------------
Modified from DETRPose (https://github.com/SebastianJanampa/DETRPose)
---------------------------------------------------------------------------------
Modified from Deformable DETR (https://github.com/fundamentalvision/Deformable-DETR)
Copyright (c) 2020 SenseTime. All Rights Reserved.
---------------------------------------------------------------------------------
Modified from Conditional DETR (https://github.com/Atten4Vis/ConditionalDETR)
Copyright (c) 2021 Microsoft. All Rights Reserved.
---------------------------------------------------------------------------------
Modified from DETR (https://github.com/facebookresearch/detr)
Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.
"""

# Modifications Copyright 2026 Lightly AG:
# - Ported from EdgeCrafter commit 87621f0 (Apache License 2.0).
# - Removed the EdgeCrafter registry and unused auxiliary outputs.
# - Return the auxiliary outputs as one dictionary per prediction head. The denoising
#   queries are created outside of the decoder.
# - Predict coordinates and scores without autocast.
# - Keep the initialized weights if a checkpoint has other classes or keypoints.
# - Added the keypoint position embeddings without in-place operations.
# - Replaced the frozen ``up`` and ``reg_scale`` parameters with a buffer.
# - Reused the deformable attention core of LT-DETR, which has a sampler that exports
#   correctly to TensorRT.
# - Added typed interfaces.
from __future__ import annotations

import logging
import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn import init

from lightly_train import _torch_helpers
from lightly_train._task_models.keypoint_detection_components.denoising import (
    KeypointDenoisingQueries,
)
from lightly_train._task_models.ltdetr_components.dfine_decoder import MLP, Gate
from lightly_train._task_models.ltdetr_components.dfine_utils import weighting_function
from lightly_train._task_models.ltdetr_components.utils import (
    bias_init_with_prob,
    bilinear_grid_sample,
    deformable_attention_core_func_v2,
    inverse_sigmoid,
)

logger = logging.getLogger(__name__)

# Keypoints are decoded with a larger eps than boxes in LT-DETR.
_INVERSE_SIGMOID_EPS = 1e-3

# ECPose always embeds the 80 COCO classes. Noised labels are thereby almost always
# wrong, also for datasets with a single class.
# TODO (Lionel, 12/26): Check if sampling from the dataset classes is better for
#   datasets with multiple classes. With a single class it would disable label noise.
_MIN_NUM_DENOISING_CLASSES = 80


class PoseTransformer(nn.Module):
    """Keypoint decoder of ECPose.

    - Every query has one instance token and one token per keypoint.
    - Class scores are predicted from the instance token, coordinates from the keypoint
      tokens. No boxes are predicted.
    """

    keypoint_bins: Tensor
    anchors: Tensor
    valid_mask: Tensor

    def __init__(
        self,
        *,
        num_classes: int,
        num_keypoints: int,
        eval_spatial_size: tuple[int, int],
        feat_strides: list[int],
        hidden_dim: int,
        num_levels: int,
        num_layers: int,
        num_queries: int,
        num_points: int,
        nhead: int,
        dim_feedforward: int,
        reg_max: int,
        reg_scale: float,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.num_keypoints = num_keypoints
        self.num_queries = num_queries
        self.num_denoising_classes = max(num_classes, _MIN_NUM_DENOISING_CLASSES)
        self.nhead = nhead

        self.decoder = PoseTransformerDecoder(
            num_layers=num_layers,
            hidden_dim=hidden_dim,
            dim_feedforward=dim_feedforward,
            num_levels=num_levels,
            nhead=nhead,
            num_points=num_points,
            reg_scale=reg_scale,
        )

        # Query content.
        self.keypoint_embedding = nn.Embedding(num_keypoints, hidden_dim)
        self.instance_embedding = nn.Embedding(1, hidden_dim)
        self.tgt_embed = nn.Embedding(num_queries, hidden_dim)
        self.denoising_class_embed = nn.Embedding(
            self.num_denoising_classes, hidden_dim
        )
        self.denoising_keypoint_embed = nn.Embedding(num_keypoints, hidden_dim)

        # Query selection.
        self.enc_output = nn.Linear(hidden_dim, hidden_dim)
        self.enc_output_norm = nn.LayerNorm(hidden_dim)
        self.enc_out_class_embed = nn.Linear(hidden_dim, num_classes)
        self.enc_pose_embed = MLP(hidden_dim, 2 * hidden_dim, 2 * num_keypoints, 4)  # type: ignore[no-untyped-call]

        # Prediction heads.
        self.class_embed = nn.ModuleList(
            nn.Linear(hidden_dim, num_classes) for _ in range(num_layers)
        )
        self.pre_pose_embed = MLP(hidden_dim, hidden_dim, 2, 3)  # type: ignore[no-untyped-call]
        self.pose_embed = nn.ModuleList(
            MLP(hidden_dim, hidden_dim, 2 * (reg_max + 1), 3)  # type: ignore[no-untyped-call]
            for _ in range(num_layers)
        )
        self.lqe_embed = nn.ModuleList(
            PoseLQE(num_keypoints=num_keypoints) for _ in range(num_layers)
        )

        self.register_buffer(
            "keypoint_bins",
            weighting_function(
                reg_max, up=torch.tensor([0.5]), reg_scale=torch.tensor([reg_scale])
            ),
            persistent=False,
        )
        anchors, valid_mask = _generate_anchors(
            spatial_shapes=[
                (eval_spatial_size[0] // stride, eval_spatial_size[1] // stride)
                for stride in feat_strides
            ]
        )
        self.register_buffer("anchors", anchors, persistent=False)
        self.register_buffer("valid_mask", valid_mask, persistent=False)

        _torch_helpers.register_load_state_dict_pre_hook(
            self, _reuse_or_reinit_class_and_keypoint_weights_hook
        )
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        # The prediction heads keep the default initialization.
        for module in [
            self.decoder,
            self.keypoint_embedding,
            self.instance_embedding,
            self.tgt_embed,
            self.denoising_class_embed,
            self.denoising_keypoint_embed,
        ]:
            for parameter in module.parameters():
                if parameter.dim() > 1:
                    init.xavier_uniform_(parameter)
        for module in self.modules():
            if isinstance(module, PoseDeformableAttention):
                module._reset_parameters()

        class_bias = bias_init_with_prob(0.01)  # type: ignore[no-untyped-call]
        for head in [self.enc_out_class_embed, *self.class_embed]:
            assert isinstance(head, nn.Linear)
            init.constant_(head.bias, class_bias)
        for mlp in [
            self.enc_pose_embed,
            self.pre_pose_embed,
            *self.pose_embed,
            *(lqe.reg_conf for lqe in self.lqe_embed),
        ]:
            assert isinstance(mlp, MLP)
            init.zeros_(mlp.layers[-1].weight)  # type: ignore[arg-type]
            init.zeros_(mlp.layers[-1].bias)  # type: ignore[arg-type]

    def forward(
        self, feats: list[Tensor], denoising: KeypointDenoisingQueries | None = None
    ) -> dict[str, Any]:
        """Predict keypoints from multi-scale features.

        Args:
            feats:
                One ``(B, hidden_dim, H, W)`` feature map per level, from the highest to
                the lowest resolution.
            denoising:
                Noised ground truth. Only used in training mode.

        Returns:
            Dictionary with:

            - ``"pred_logits"``: Shape ``(B, num_queries, num_classes)``.
            - ``"pred_keypoints"``: Shape ``(B, num_queries, num_keypoints, 2)``.
              Normalized ``(x, y)`` coordinates relative to the model input size.

            In training mode also the predictions of the other heads, as dictionaries
            with the same two keys:

            - ``"aux_outputs"``: List with all layers except the last.
            - ``"pre_outputs"``: Initial prediction of the first layer.
            - ``"enc_outputs"``: Prediction of the query selection.
            - ``"dn_outputs"``: List with the denoising queries of all layers. Only
              with ``denoising``.
            - ``"dn_pre_outputs"``: Initial prediction for the denoising queries. Only
              with ``denoising``.
        """
        spatial_shapes = [(feat.shape[-2], feat.shape[-1]) for feat in feats]
        memory = torch.cat([feat.flatten(2).permute(0, 2, 1) for feat in feats], dim=1)

        queries = self._get_queries(batch_size=memory.shape[0])
        enc_logits, enc_keypoints = self._select_queries(
            memory, spatial_shapes=spatial_shapes
        )
        reference_points = torch.cat(
            [enc_keypoints.mean(dim=2, keepdim=True), enc_keypoints], dim=2
        )
        attn_mask: Tensor | None = None
        num_denoising = 0
        if self.training:
            reference_points = reference_points.detach()
            if denoising is not None:
                num_denoising = denoising.labels.shape[1]
                queries = torch.cat(
                    [self._get_denoising_queries(denoising), queries], dim=1
                )
                reference_points = torch.cat(
                    [denoising.reference_points, reference_points], dim=1
                )
                attn_mask = denoising.attn_mask

        outputs, pre_outputs = self.decoder(
            queries=queries,
            reference_points=reference_points,
            value=memory.reshape(memory.shape[0], memory.shape[1], self.nhead, -1),
            spatial_shapes=spatial_shapes,
            score_feat=feats[0],
            keypoint_bins=self.keypoint_bins,
            class_embed=self.class_embed,
            pre_pose_embed=self.pre_pose_embed,
            pose_embed=self.pose_embed,
            lqe_embed=self.lqe_embed,
            attn_mask=attn_mask,
        )
        if not self.training:
            return _to_dict(outputs[-1])

        matching = slice(num_denoising, None)
        result: dict[str, Any] = _to_dict(outputs[-1], queries=matching)
        result["aux_outputs"] = [
            _to_dict(output, queries=matching) for output in outputs[:-1]
        ]
        result["pre_outputs"] = _to_dict(pre_outputs, queries=matching)
        result["enc_outputs"] = _to_dict((enc_logits, enc_keypoints))
        if denoising is not None:
            noised = slice(0, num_denoising)
            result["dn_outputs"] = [
                _to_dict(output, queries=noised) for output in outputs
            ]
            result["dn_pre_outputs"] = _to_dict(pre_outputs, queries=noised)
        return result

    def _get_queries(self, batch_size: int) -> Tensor:
        """Returns ``(B, num_queries, 1 + num_keypoints, hidden_dim)`` queries."""
        keypoint_queries = (
            self.tgt_embed.weight[:, None] + self.keypoint_embedding.weight[None]
        )
        instance_queries = self.instance_embedding.weight[None].expand(
            self.num_queries, -1, -1
        )
        queries = torch.cat([instance_queries, keypoint_queries], dim=1)
        return queries[None].expand(batch_size, -1, -1, -1)

    def _get_denoising_queries(self, denoising: KeypointDenoisingQueries) -> Tensor:
        """Returns ``(B, N, 1 + num_keypoints, hidden_dim)`` queries."""
        instance_queries = self.denoising_class_embed(denoising.labels)[:, :, None]
        keypoint_queries = self.denoising_keypoint_embed.weight.expand(
            *denoising.labels.shape, -1, -1
        )
        queries = torch.cat([instance_queries, keypoint_queries], dim=2)
        return queries * denoising.is_valid[:, :, None, None]

    def _select_queries(
        self, memory: Tensor, spatial_shapes: list[tuple[int, int]]
    ) -> tuple[Tensor, Tensor]:
        """Predicts instances at the locations with the highest class scores.

        Returns:
            Logits of shape ``(B, num_queries, num_classes)`` and normalized keypoints
            of shape ``(B, num_queries, num_keypoints, 2)``.
        """
        anchors, valid_mask = self.anchors, self.valid_mask
        if self.training:
            # Training images can have a different size.
            anchors, valid_mask = (
                x.to(memory.device) for x in _generate_anchors(spatial_shapes)
            )

        memory = memory.masked_fill(~valid_mask, 0.0)
        memory = self.enc_output_norm(self.enc_output(memory))
        logits = self.enc_out_class_embed(memory)
        index = logits.max(dim=-1).values.topk(self.num_queries, dim=1).indices
        index = index[..., None]

        anchors = anchors.expand(memory.shape[0], -1, -1)
        anchors = anchors.gather(1, index.expand(-1, -1, 2))
        logits = logits.gather(1, index.expand(-1, -1, logits.shape[-1]))
        memory = memory.gather(1, index.expand(-1, -1, memory.shape[-1]))
        with _torch_helpers.autocast_disabled(memory.device.type):
            offsets = self.enc_pose_embed(_to_param_dtype(memory, self.enc_pose_embed))
        offsets = offsets.reshape(-1, self.num_queries, self.num_keypoints, 2)
        logits = _to_param_dtype(logits, self.enc_out_class_embed)
        return logits, torch.sigmoid(offsets + anchors[:, :, None])


class PoseTransformerDecoder(nn.Module):
    dim_t: Tensor

    def __init__(
        self,
        *,
        num_layers: int,
        hidden_dim: int,
        dim_feedforward: int,
        num_levels: int,
        nhead: int,
        num_points: int,
        reg_scale: float,
    ) -> None:
        super().__init__()
        self.reg_scale = reg_scale
        self.layers = nn.ModuleList(
            PoseTransformerDecoderLayer(
                hidden_dim=hidden_dim,
                dim_feedforward=dim_feedforward,
                num_levels=num_levels,
                nhead=nhead,
                num_points=num_points,
            )
            for _ in range(num_layers)
        )
        self.half_pose_ref_point_head = MLP(hidden_dim, hidden_dim, hidden_dim, 2)  # type: ignore[no-untyped-call]

        dim = hidden_dim // 2
        dim_t = torch.arange(dim, dtype=torch.float32)
        dim_t = 10000 ** (2 * (dim_t // 2) / dim)
        self.register_buffer("dim_t", dim_t, persistent=False)

    def forward(
        self,
        *,
        queries: Tensor,
        reference_points: Tensor,
        value: Tensor,
        spatial_shapes: list[tuple[int, int]],
        score_feat: Tensor,
        keypoint_bins: Tensor,
        class_embed: nn.ModuleList,
        pre_pose_embed: nn.Module,
        pose_embed: nn.ModuleList,
        lqe_embed: nn.ModuleList,
        attn_mask: Tensor | None = None,
    ) -> tuple[list[tuple[Tensor, Tensor]], tuple[Tensor, Tensor]]:
        """Refine the queries.

        Args:
            queries: Shape ``(B, N, 1 + num_keypoints, hidden_dim)``.
            reference_points:
                Shape ``(B, N, 1 + num_keypoints, 2)``. Normalized center and keypoints.
            value: Shape ``(B, num_locations, nhead, hidden_dim // nhead)``.
            spatial_shapes: ``(height, width)`` per feature level.
            score_feat: Feature map used to estimate the quality of the predictions.
            keypoint_bins: Offsets represented by the predicted distributions.
            attn_mask:
                Shape ``(N, N)``. True where attention between instances is blocked.

        Returns:
            The logits and normalized keypoints of every layer in training mode and of
            the last layer otherwise, and the initial logits and keypoints of the first
            layer.
        """
        output = queries
        initial_logits = initial_keypoints = start_keypoints = reference_points
        distribution: Tensor | None = None
        outputs = []

        for layer_index, layer in enumerate(self.layers):
            pos_embed = self.half_pose_ref_point_head(
                self._sine_embedding(reference_points[:, :, 1:])
            )
            output = _add_keypoint_pos_embed(output, pos_embed)
            # Must include the position embeddings. ECPose adds them in place, which also
            # changes the output of the previous layer. Checkpoints depend on this.
            # TODO(Lionel, 12/26): Take the tokens before adding the position embeddings
            # once compatibility with the ECPose weights is no longer needed. Needs a
            # benchmark with newly trained models first.
            previous_keypoint_tokens = output[:, :, 1:]
            if self.training:
                previous_keypoint_tokens = previous_keypoint_tokens.detach()

            output = layer(
                target=output,
                keypoint_pos_embed=pos_embed,
                reference_points=reference_points,
                value=value,
                spatial_shapes=spatial_shapes,
                attn_mask=attn_mask,
            )

            # Coordinates and scores need full precision.
            with _torch_helpers.autocast_disabled(output.device.type):
                output = _to_param_dtype(output, pre_pose_embed)
                instance_tokens, keypoint_tokens = output[:, :, 0], output[:, :, 1:]

                if layer_index == 0:
                    initial_logits = class_embed[0](instance_tokens)
                    initial_keypoints = torch.sigmoid(
                        pre_pose_embed(keypoint_tokens)
                        + inverse_sigmoid(
                            reference_points[:, :, 1:], eps=_INVERSE_SIGMOID_EPS
                        )
                    )
                    start_keypoints = initial_keypoints
                    if self.training:
                        start_keypoints = start_keypoints.detach()

                # Every layer refines the distribution of the previous layer.
                if distribution is None:
                    distribution = pose_embed[layer_index](keypoint_tokens)
                else:
                    distribution = distribution + pose_embed[layer_index](
                        keypoint_tokens
                        + _to_param_dtype(previous_keypoint_tokens, pre_pose_embed)
                    )
                keypoints = (
                    start_keypoints
                    + _integrate(distribution, bins=keypoint_bins) / self.reg_scale
                )

                if self.training or layer_index == len(self.layers) - 1:
                    logits = lqe_embed[layer_index](
                        logits=class_embed[layer_index](instance_tokens),
                        keypoints=keypoints,
                        feat=_to_param_dtype(score_feat, pre_pose_embed),
                    )
                    outputs.append((logits, keypoints))

                reference_points = torch.cat(
                    [keypoints.mean(dim=2, keepdim=True), keypoints], dim=2
                )
                if self.training:
                    reference_points = reference_points.detach()

        return outputs, (initial_logits, initial_keypoints)

    def _sine_embedding(self, keypoints: Tensor) -> Tensor:
        """Embeds ``(..., 2)`` coordinates into ``(..., hidden_dim)``."""
        # (..., 2, hidden_dim // 2)
        angles = keypoints[..., None] * 2 * math.pi / self.dim_t
        embedding = torch.stack(
            [angles[..., 0::2].sin(), angles[..., 1::2].cos()], dim=-1
        ).flatten(-2)
        return torch.cat([embedding[..., 1, :], embedding[..., 0, :]], dim=-1)


class PoseTransformerDecoderLayer(nn.Module):
    def __init__(
        self,
        *,
        hidden_dim: int,
        dim_feedforward: int,
        num_levels: int,
        nhead: int,
        num_points: int,
    ) -> None:
        super().__init__()
        # Attention between the tokens of an instance.
        self.within_attn = nn.MultiheadAttention(hidden_dim, nhead, batch_first=True)
        self.within_norm = nn.LayerNorm(hidden_dim)
        # Attention between the same token of all instances.
        self.across_attn = nn.MultiheadAttention(hidden_dim, nhead, batch_first=True)
        self.across_norm = nn.LayerNorm(hidden_dim)
        self.cross_attn = PoseDeformableAttention(
            hidden_dim=hidden_dim,
            num_levels=num_levels,
            nhead=nhead,
            num_points=num_points,
        )
        self.gateway = Gate(hidden_dim)  # type: ignore[no-untyped-call]
        self.linear1 = nn.Linear(hidden_dim, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        *,
        target: Tensor,
        keypoint_pos_embed: Tensor,
        reference_points: Tensor,
        value: Tensor,
        spatial_shapes: list[tuple[int, int]],
        attn_mask: Tensor | None = None,
    ) -> Tensor:
        """Update the queries.

        Args:
            target:
                Shape ``(B, num_queries, 1 + num_keypoints, hidden_dim)``. Already
                includes ``keypoint_pos_embed``.
            keypoint_pos_embed:
                Shape ``(B, num_queries, num_keypoints, hidden_dim)``.
            reference_points:
                Shape ``(B, num_queries, 1 + num_keypoints, 2)``.
            value:
                Shape ``(B, num_locations, nhead, hidden_dim // nhead)``.
            spatial_shapes:
                ``(height, width)`` per feature level.
            attn_mask:
                Shape ``(num_queries, num_queries)``. True where attention between
                instances is blocked.
        """
        _, num_queries, num_tokens, hidden_dim = target.shape

        x = target.flatten(0, 1)
        x = self.within_norm(x + _self_attention(self.within_attn, x))
        x = x.reshape(-1, num_queries, num_tokens, hidden_dim)

        x = x.transpose(1, 2).flatten(0, 1)
        x = self.across_norm(x + _self_attention(self.across_attn, x, attn_mask))
        x = x.reshape(-1, num_tokens, num_queries, hidden_dim).transpose(1, 2)

        x = _add_keypoint_pos_embed(x, keypoint_pos_embed)
        attended = self.cross_attn(
            query=x.flatten(1, 2),
            reference_points=reference_points.flatten(1, 2),
            value=value,
            spatial_shapes=spatial_shapes,
        ).reshape(-1, num_queries, num_tokens, hidden_dim)
        x = self.gateway(x, attended)

        x = x + self.linear2(F.relu(self.linear1(x)))
        output: Tensor = self.norm2(x.clamp(min=-65504, max=65504))
        return output


class PoseDeformableAttention(nn.Module):
    """Multi-scale deformable attention around reference points."""

    def __init__(
        self, *, hidden_dim: int, num_levels: int, nhead: int, num_points: int
    ) -> None:
        super().__init__()
        self.nhead = nhead
        self.num_points_list = [num_points] * num_levels
        self.method = "default"

        total_points = num_levels * num_points
        self.sampling_offsets = nn.Linear(hidden_dim, nhead * total_points * 2)
        self.attention_weights = nn.Linear(hidden_dim, nhead * total_points)
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        theta = torch.arange(self.nhead) * (2.0 * math.pi / self.nhead)
        directions = torch.stack([theta.cos(), theta.sin()], dim=-1)
        directions = directions / directions.abs().amax(dim=-1, keepdim=True)
        distances = torch.cat(
            [torch.arange(1, num + 1) for num in self.num_points_list]
        )
        offsets = directions[:, None] * distances[None, :, None]
        init.zeros_(self.sampling_offsets.weight)
        with torch.no_grad():
            self.sampling_offsets.bias.copy_(offsets.flatten())
        init.zeros_(self.attention_weights.weight)
        init.zeros_(self.attention_weights.bias)

    def convert_to_onnx_export(self) -> None:
        # TensorRT converts ONNX GridSample incorrectly for deformable attention.
        self.method = "bilinear_gather"

    def forward(
        self,
        *,
        query: Tensor,
        reference_points: Tensor,
        value: Tensor,
        spatial_shapes: list[tuple[int, int]],
    ) -> Tensor:
        """Sample ``value`` around the reference points.

        Args:
            query: Shape ``(B, N, hidden_dim)``.
            reference_points: Shape ``(B, N, 2)``. Normalized ``(x, y)`` coordinates.
            value: Shape ``(B, num_locations, nhead, hidden_dim // nhead)``.
            spatial_shapes: ``(height, width)`` per feature level.

        Returns:
            Tensor of shape ``(B, N, hidden_dim)``.
        """
        num_queries = query.shape[1]
        total_points = sum(self.num_points_list)
        offsets = self.sampling_offsets(query).reshape(
            -1, num_queries, self.nhead, total_points, 2
        )
        weights = self.attention_weights(query).reshape(
            -1, num_queries, self.nhead, total_points
        )
        # Offsets are in pixels of the respective feature level.
        level_sizes = offsets.new_tensor(
            [
                [width, height]
                for (height, width), num in zip(spatial_shapes, self.num_points_list)
                for _ in range(num)
            ]
        )
        output: Tensor = deformable_attention_core_func_v2(
            value=value,
            value_spatial_shapes=spatial_shapes,
            sampling_locations=(
                reference_points[:, :, None, None] + offsets / level_sizes
            ),
            attention_weights=weights.softmax(dim=-1),
            num_points_list=self.num_points_list,
            method=self.method,
        )
        return output


class PoseLQE(nn.Module):
    """Location quality estimator.

    Refines the class logits with the feature values at the predicted keypoints.
    """

    def __init__(
        self,
        *,
        num_keypoints: int,
        topk: int = 4,
        hidden_dim: int = 256,
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        self.topk = topk
        self.use_grid_sample = True
        self.reg_conf = MLP(num_keypoints * (topk + 1), hidden_dim, 1, num_layers)  # type: ignore[no-untyped-call]

    def convert_to_onnx_export(self) -> None:
        # TensorRT converts ONNX GridSample incorrectly.
        self.use_grid_sample = False

    def forward(self, *, logits: Tensor, keypoints: Tensor, feat: Tensor) -> Tensor:
        """Returns logits of shape ``(B, num_queries, num_classes)``.

        Args:
            logits: Shape ``(B, num_queries, num_classes)``.
            keypoints:
                Shape ``(B, num_queries, num_keypoints, 2)``. Normalized coordinates.
            feat: Shape ``(B, hidden_dim, H, W)``.
        """
        grid = 2 * keypoints - 1
        if self.use_grid_sample:
            samples = F.grid_sample(
                feat, grid, mode="bilinear", padding_mode="zeros", align_corners=False
            )
        else:
            samples = bilinear_grid_sample(feat, grid)
        # (B, num_queries, num_keypoints, topk)
        top_values = samples.permute(0, 2, 3, 1).topk(self.topk, dim=-1).values
        statistics = torch.cat(
            [top_values, top_values.mean(dim=-1, keepdim=True)], dim=-1
        )
        quality: Tensor = self.reg_conf(statistics.flatten(2))
        return logits + quality


def _to_dict(
    output: tuple[Tensor, Tensor], queries: slice = slice(None)
) -> dict[str, Any]:
    logits, keypoints = output
    return {
        "pred_logits": logits[:, queries],
        "pred_keypoints": keypoints[:, queries],
    }


def _to_param_dtype(x: Tensor, module: nn.Module) -> Tensor:
    return x.to(dtype=next(module.parameters()).dtype)


def _reuse_or_reinit_class_and_keypoint_weights_hook(
    module: nn.Module,
    state_dict: dict[str, Any],
    prefix: str,
    *args: Any,
    **kwargs: Any,
) -> None:
    """Keep the initialized weights if the checkpoint has other classes or keypoints."""
    assert isinstance(module, PoseTransformer)
    submodules: dict[str, nn.Module] = {
        "keypoint_embedding": module.keypoint_embedding,
        "denoising_class_embed": module.denoising_class_embed,
        "denoising_keypoint_embed": module.denoising_keypoint_embed,
        "enc_out_class_embed": module.enc_out_class_embed,
        "enc_pose_embed": module.enc_pose_embed,
        "class_embed": module.class_embed,
        "lqe_embed": module.lqe_embed,
    }
    reinitialized = []
    for submodule_name, submodule in submodules.items():
        for name, parameter in submodule.named_parameters(prefix=submodule_name):
            checkpoint_parameter = state_dict.get(f"{prefix}{name}")
            if (
                checkpoint_parameter is not None
                and checkpoint_parameter.shape != parameter.shape
            ):
                state_dict[f"{prefix}{name}"] = parameter.detach().clone()
                reinitialized.append(name)
    if reinitialized:
        logger.info(
            "Checkpoint has a different number of classes or keypoints. Reinitialized "
            f"{reinitialized}."
        )


def _self_attention(
    attention: nn.MultiheadAttention, x: Tensor, attn_mask: Tensor | None = None
) -> Tensor:
    # PyTorch uses a fast path if query, key, and value are the same object. It cannot
    # be exported with a dynamic batch size.
    output: Tensor = attention(
        query=x, key=x, value=x.view_as(x), attn_mask=attn_mask, need_weights=False
    )[0]
    return output


def _add_keypoint_pos_embed(tokens: Tensor, pos_embed: Tensor) -> Tensor:
    """Add position embeddings to the keypoint tokens, not to the instance token."""
    return torch.cat([tokens[:, :, :1], tokens[:, :, 1:] + pos_embed], dim=2)


def _integrate(distribution: Tensor, bins: Tensor) -> Tensor:
    """Expected ``(..., 2)`` offsets of ``(..., 2 * num_bins)`` distribution logits."""
    distribution = distribution.reshape(*distribution.shape[:-1], 2, bins.shape[0])
    return F.linear(distribution.softmax(dim=-1), bins[None]).squeeze(-1)


def _generate_anchors(
    spatial_shapes: list[tuple[int, int]],
) -> tuple[Tensor, Tensor]:
    """Returns one anchor per feature location.

    Returns:
        Logits of the normalized ``(x, y)`` centers with shape
        ``(1, num_locations, 2)``, and a mask of shape ``(1, num_locations, 1)`` that is
        False for locations at the image border.
    """
    centers = []
    for height, width in spatial_shapes:
        y, x = torch.meshgrid(
            (torch.arange(height) + 0.5) / height,
            (torch.arange(width) + 0.5) / width,
            indexing="ij",
        )
        centers.append(torch.stack([x, y], dim=-1).reshape(1, -1, 2))
    anchors = torch.cat(centers, dim=1)
    valid_mask = ((anchors > 0.01) & (anchors < 0.99)).all(dim=-1, keepdim=True)
    return torch.log(anchors / (1 - anchors)), valid_mask
