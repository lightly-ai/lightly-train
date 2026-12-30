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
# limitations under the License.#
"""Copyright(c) 2023 lyuwenyu. All Rights Reserved.
Modifications Copyright (c) 2024 The DEIM Authors. All Rights Reserved.
Modifications Copyright (c) 2026 The RiO-DETR Authors. All Rights Reserved.
"""

# Modifications Copyright 2026 Lightly AG:
# - Ported the oriented RT-DETRv2 decoder from RiO-DETR commit 125c132 (Apache License
#   2.0) as subclasses of the RT-DETRv2 decoder.
# - Added support for non-square images. Results for square images are identical.
# - Added FP32 guards around the box refinement.
# - Added typed interfaces.
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import torch
from torch import Tensor, nn

from lightly_train import _torch_helpers
from lightly_train._task_models.ltdetr_components.rtdetrv2_decoder import (
    MSDeformableAttention,
    RTDETRTransformerv2,
    TransformerDecoder,
    TransformerDecoderLayer,
)
from lightly_train._task_models.ltdetr_components.utils import inverse_sigmoid


class OrientedMSDeformableAttention(MSDeformableAttention):
    def get_sampling_locations(
        self,
        reference_points: Tensor,
        sampling_offsets: Tensor,
        value_spatial_shapes: Sequence[Sequence[int]],
    ) -> Tensor:
        """Returns normalized (x, y) locations.

        Args:
            reference_points: Boxes with shape (B, Q, 1, 5). See RTDETRTransformerv2OBB.
            sampling_offsets: Shape (B, Q, num_heads, num_points, 2).
            value_spatial_shapes: (height, width) per level.
        """
        num_points_scale: Tensor = self.num_points_scale.to(  # type: ignore[operator, assignment]
            dtype=sampling_offsets.dtype
        ).unsqueeze(-1)
        angles = reference_points[..., 4] * math.pi
        cos, sin = angles.cos(), angles.sin()
        w, h = reference_points[..., 2], reference_points[..., 3]
        # RiO-DETR rotates the size of the box and not the offsets.
        sizes = torch.stack([cos * w - sin * h, sin * w + cos * h], dim=-1)
        # Box sizes are relative to the longer side of the image.
        height, width = value_spatial_shapes[0]
        longer_side = max(height, width)
        sizes = sizes * sizes.new_tensor([longer_side / width, longer_side / height])
        offsets = (
            sampling_offsets * num_points_scale * sizes[:, :, None] * self.offset_scale
        )
        locations: Tensor = reference_points[:, :, None, :, :2] + offsets
        return locations


class OrientedTransformerDecoderLayer(TransformerDecoderLayer):
    cross_attn_cls = OrientedMSDeformableAttention


class OrientedTransformerDecoder(TransformerDecoder):
    def forward(
        self,
        target: Tensor,
        ref_points_unact: Tensor,
        memory: Tensor,
        memory_spatial_shapes: Sequence[Sequence[int]],
        bbox_head: nn.ModuleList,
        score_head: nn.ModuleList,
        query_pos_head: nn.Module,
        attn_mask: Tensor | None = None,
        memory_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Returns the boxes and logits of all layers, or of the last layer in eval."""
        all_boxes, all_logits = [], []
        # Boxes of the previous layer. Only the training outputs use their gradients.
        boxes = ref_points_unact.sigmoid()
        output = target
        for i, layer in enumerate(self.layers):
            boxes_detach = boxes.detach()
            output = layer(
                output,
                boxes_detach.unsqueeze(2),
                memory,
                memory_spatial_shapes,
                attn_mask,
                memory_mask,
                query_pos_head(boxes_detach),
            )
            # The box head can overflow in fp16.
            with _torch_helpers.autocast_disabled(output.device.type):
                delta = bbox_head[i](output.float())
                next_boxes = (delta + inverse_sigmoid(boxes_detach.float())).sigmoid()
                if self.training:
                    all_boxes.append(
                        next_boxes
                        if i == 0
                        else (delta + inverse_sigmoid(boxes.float())).sigmoid()
                    )
            if self.training:
                all_logits.append(score_head[i](output))
            elif i == self.eval_idx:
                all_logits.append(score_head[i](output))
                all_boxes.append(next_boxes.to(dtype=output.dtype))
                break
            boxes = next_boxes.to(dtype=output.dtype)
        return torch.stack(all_boxes), torch.stack(all_logits)


class RTDETRTransformerv2OBB(RTDETRTransformerv2):
    """RT-DETRv2 decoder for oriented boxes.

    Boxes are (cx, cy, w, h, angle) in [0, 1]:
        - cx and cy are relative to the image width and height.
        - w and h are relative to the longer side of the image.
        - angle is the direction of w divided by pi, clockwise in the image.
    """

    box_dim = 5
    decoder_layer_cls = OrientedTransformerDecoderLayer
    decoder_cls = OrientedTransformerDecoder

    def _generate_anchors(self, *args: Any, **kwargs: Any) -> tuple[Tensor, Tensor]:
        anchors, valid_mask = super()._generate_anchors(*args, **kwargs)  # type: ignore[no-untyped-call]
        # Before the sigmoid. Corresponds to an angle of pi / 2.
        angles = torch.zeros_like(anchors[..., :1])
        return torch.cat([anchors, angles], dim=-1), valid_mask
