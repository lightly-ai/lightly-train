#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

import math

import pytest
import torch
from torch import Tensor

from lightly_train._task_models.ltdetr_components.rtdetrv2_obb_decoder import (
    OrientedMSDeformableAttention,
    RTDETRTransformerv2OBB,
)


def _create_decoder(image_size: tuple[int, int] = (64, 64)) -> RTDETRTransformerv2OBB:
    decoder = RTDETRTransformerv2OBB(  # type: ignore[no-untyped-call]
        num_classes=3,
        hidden_dim=16,
        num_queries=10,
        feat_channels=[16, 16, 16],
        num_points=[4, 4, 4],
        num_layers=3,
        dim_feedforward=32,
        eval_spatial_size=image_size,
    )
    # The box heads are initialized with zeros.
    for head in [decoder.enc_bbox_head, *decoder.dec_bbox_head]:
        torch.nn.init.normal_(head.layers[-1].weight, std=0.1)
    return decoder


def _create_features(image_size: tuple[int, int] = (64, 64)) -> list[Tensor]:
    height, width = image_size
    return [torch.rand(2, 16, height // s, width // s) for s in (8, 16, 32)]


class TestOrientedMSDeformableAttention:
    @pytest.mark.parametrize(
        "spatial_shape, angle, expected_size",
        [
            ((8, 8), 0.0, (0.4, 0.2)),
            ((8, 8), 0.5, (-0.2, 0.4)),
            # w and h are relative to the width, which is the longer side.
            ((4, 8), 0.0, (0.4, 0.4)),
            ((4, 8), 0.5, (-0.2, 0.8)),
        ],
    )
    def test_get_sampling_locations(
        self,
        spatial_shape: tuple[int, int],
        angle: float,
        expected_size: tuple[float, float],
    ) -> None:
        attention = OrientedMSDeformableAttention(  # type: ignore[no-untyped-call]
            embed_dim=16, num_heads=2, num_levels=1, num_points=4
        )
        sampling_offsets = torch.randn(1, 1, 2, 4, 2)

        locations = attention.get_sampling_locations(
            reference_points=torch.tensor([[[[0.5, 0.6, 0.4, 0.2, angle]]]]),
            sampling_offsets=sampling_offsets,
            num_points_scale=torch.full((4, 1), 0.25),
            value_spatial_shapes=[spatial_shape],
        )

        # The size is rotated and not the offsets. The offset scale is 0.5.
        expected = torch.tensor([0.5, 0.6]) + (
            sampling_offsets * 0.25 * torch.tensor(expected_size) * 0.5
        )
        torch.testing.assert_close(locations, expected)


class TestRTDETRTransformerv2OBB:
    @pytest.mark.parametrize("image_size", [(64, 64), (64, 128)])
    def test_forward__eval(self, image_size: tuple[int, int]) -> None:
        decoder = _create_decoder(image_size=image_size).eval()

        output = decoder(_create_features(image_size))

        assert set(output) == {"pred_logits", "pred_boxes"}
        assert output["pred_logits"].shape == (2, 10, 3)
        assert output["pred_boxes"].shape == (2, 10, 5)
        assert output["pred_boxes"].min() >= 0
        assert output["pred_boxes"].max() <= 1

    def test_forward__eval_boxes_are_fp32_with_autocast(self) -> None:
        decoder = _create_decoder().eval()

        with torch.autocast("cpu", dtype=torch.bfloat16):
            output = decoder(_create_features())

        assert output["pred_boxes"].dtype == torch.float32

    def test_forward__train_boxes_match_eval_boxes(self) -> None:
        decoder = _create_decoder()
        features = _create_features()
        # Batch norm behaves differently in training.
        decoder.train().input_proj.eval()
        train_output = decoder(features)

        eval_output = decoder.eval()(features)

        assert len(train_output["aux_outputs"]) == 2
        torch.testing.assert_close(
            train_output["pred_boxes"], eval_output["pred_boxes"]
        )
        torch.testing.assert_close(
            train_output["pred_logits"], eval_output["pred_logits"]
        )

    def test_forward__box_gradients_reach_previous_layer(self) -> None:
        decoder = _create_decoder().train()

        decoder(_create_features())["pred_boxes"].sum().backward()

        # Boxes are refined relative to the box of the previous layer only.
        for i, has_gradient in enumerate([False, True, True]):
            grad = decoder.get_parameter(f"dec_bbox_head.{i}.layers.2.weight").grad
            assert grad is not None
            assert bool(grad.any()) == has_gradient

    def test_generate_anchors(self) -> None:
        anchors, valid_mask = _create_decoder()._generate_anchors()

        assert anchors.shape == (1, 84, 5)
        assert valid_mask.shape == (1, 84, 1)
        # Anchors are squares that double in size with every level.
        sizes = anchors[0, :, 2:4].sigmoid()
        expected_sizes = torch.tensor([0.05] * 64 + [0.1] * 16 + [0.2] * 4)
        is_valid = valid_mask[0, :, 0]
        torch.testing.assert_close(
            sizes[is_valid], expected_sizes[is_valid, None].expand(-1, 2)
        )
        angles = anchors[..., 4].sigmoid() * math.pi
        torch.testing.assert_close(angles, torch.full_like(angles, math.pi / 2))
