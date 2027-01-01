#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

import pytest
import torch
from torch import Tensor

from lightly_train._task_models.keypoint_detection_components.denoising import (
    get_keypoint_denoising_queries,
)
from lightly_train._task_models.keypoint_detection_components.pose_decoder import (
    PoseDeformableAttention,
    PoseLQE,
    PoseTransformer,
    PoseTransformerDecoderLayer,
)
from lightly_train._task_models.keypoint_detection_components.targets import (
    KeypointTargets,
)


def _create_model(
    num_classes: int = 1,
    num_keypoints: int = 17,
    image_size: tuple[int, int] = (64, 64),
) -> PoseTransformer:
    return PoseTransformer(
        num_classes=num_classes,
        num_keypoints=num_keypoints,
        eval_spatial_size=image_size,
        feat_strides=[8, 16, 32],
        hidden_dim=16,
        num_levels=3,
        num_layers=3,
        num_queries=5,
        num_points=4,
        nhead=8,
        dim_feedforward=32,
        reg_max=32,
        reg_scale=4.0,
    )


def _create_feats(batch_size: int, image_size: tuple[int, int]) -> list[Tensor]:
    height, width = image_size
    return [torch.randn(batch_size, 16, height // s, width // s) for s in (8, 16, 32)]


def _create_target(num_targets: int) -> KeypointTargets:
    return KeypointTargets(
        labels=torch.zeros(num_targets, dtype=torch.long),
        boxes=torch.rand(num_targets, 4),
        keypoints=torch.rand(num_targets, 3, 2),
        is_labeled=torch.ones(num_targets, 3),
        areas=torch.full((num_targets,), 0.1),
    )


def _randomize_heads(model: PoseTransformer) -> None:
    # The last layers of the heads are initialized to zero.
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "embed" in name and not parameter.any():
                parameter.normal_(std=0.5)


class TestPoseTransformer:
    def test_init__parameters(self) -> None:
        model = _create_model()

        layer = model.decoder.layers[0]
        assert isinstance(layer, PoseTransformerDecoderLayer)
        # Bound of the Xavier uniform distribution for a square matrix.
        bound = (6 / (16 + 16)) ** 0.5
        for attention in (layer.within_attn, layer.across_attn):
            assert 0.9 * bound < attention.out_proj.weight.abs().max() <= bound
        assert not layer.cross_attn.sampling_offsets.weight.any()
        assert layer.cross_attn.sampling_offsets.bias.any()

    # An odd number of keypoints and queries must work.
    @pytest.mark.parametrize("num_keypoints", [1, 3, 17])
    @pytest.mark.parametrize("num_classes", [1, 3])
    @pytest.mark.parametrize("image_size", [(64, 64), (64, 96)])
    def test_forward(
        self, num_keypoints: int, num_classes: int, image_size: tuple[int, int]
    ) -> None:
        model = _create_model(
            num_classes=num_classes, num_keypoints=num_keypoints, image_size=image_size
        ).eval()

        output = model(_create_feats(batch_size=3, image_size=image_size))

        assert output["pred_logits"].shape == (3, 5, num_classes)
        assert output["pred_keypoints"].shape == (3, 5, num_keypoints, 2)
        assert all(value.isfinite().all() for value in output.values())

    def test_forward__same_in_train_and_eval_mode(self) -> None:
        model = _create_model()
        _randomize_heads(model)
        feats = _create_feats(batch_size=2, image_size=(64, 64))

        output_train = model.train()(feats)
        output_eval = model.eval()(feats)

        for name, value in output_eval.items():
            torch.testing.assert_close(output_train[name], value)

    def test_forward__train(self) -> None:
        model = _create_model(num_keypoints=3).train()
        _randomize_heads(model)
        feats = _create_feats(batch_size=2, image_size=(64, 64))
        targets = [_create_target(2), _create_target(0)]
        denoising = get_keypoint_denoising_queries(
            targets=targets,
            sigmas=torch.full((3,), 0.1),
            num_queries=model.num_queries,
            num_classes=model.num_denoising_classes,
            image_size=(64, 64),
        )
        num_denoising = denoising.labels.shape[1]

        outputs = model(feats, denoising=denoising)
        outputs_without_denoising = model(feats)

        matching_heads = [
            outputs,
            *outputs["aux_outputs"],
            outputs["pre_outputs"],
            outputs["enc_outputs"],
        ]
        denoising_heads = [*outputs["dn_outputs"], outputs["dn_pre_outputs"]]
        assert len(outputs["aux_outputs"]) == 2
        assert len(outputs["dn_outputs"]) == 3
        for heads, num_queries in [
            (matching_heads, 5),
            (denoising_heads, num_denoising),
        ]:
            for head in heads:
                assert head["pred_logits"].shape == (2, num_queries, 1)
                assert head["pred_keypoints"].shape == (2, num_queries, 3, 2)
        # Matching queries cannot see the denoising queries.
        for name in ["pred_logits", "pred_keypoints"]:
            torch.testing.assert_close(
                outputs[name], outputs_without_denoising[name], atol=1e-5, rtol=1e-4
            )

    # DDP requires a gradient for all parameters, also without targets.
    @pytest.mark.parametrize("num_targets", [2, 0])
    def test_forward__train_all_parameters_have_gradients(
        self, num_targets: int
    ) -> None:
        model = _create_model(num_keypoints=3).train()
        denoising = get_keypoint_denoising_queries(
            targets=[_create_target(num_targets)],
            sigmas=torch.full((3,), 0.1),
            num_queries=model.num_queries,
            num_classes=model.num_denoising_classes,
            image_size=(64, 64),
        )

        outputs = model(
            _create_feats(batch_size=1, image_size=(64, 64)), denoising=denoising
        )
        heads = [
            outputs,
            *outputs["aux_outputs"],
            outputs["pre_outputs"],
            outputs["enc_outputs"],
            *outputs["dn_outputs"],
            outputs["dn_pre_outputs"],
        ]
        loss = torch.stack(
            [head["pred_logits"].sum() + head["pred_keypoints"].sum() for head in heads]
        ).sum()
        loss.backward()  # type: ignore[no-untyped-call]

        assert [n for n, p in model.named_parameters() if p.grad is None] == []

    def test_forward__train_with_other_image_size(self) -> None:
        model = _create_model(image_size=(64, 64)).train()

        outputs = model(_create_feats(batch_size=2, image_size=(96, 64)))

        assert outputs["pred_keypoints"].shape == (2, 5, 17, 2)

    def test_load_state_dict__other_classes_and_keypoints(self) -> None:
        checkpoint = _create_model(num_classes=2, num_keypoints=17).state_dict()
        model = _create_model(num_classes=1, num_keypoints=3)
        initialized = {k: v.clone() for k, v in model.state_dict().items()}

        model.load_state_dict(checkpoint)

        for name, value in model.state_dict().items():
            is_reused = checkpoint[name].shape == value.shape
            expected = checkpoint[name] if is_reused else initialized[name]
            assert torch.equal(value, expected)
        assert torch.equal(model.tgt_embed.weight, checkpoint["tgt_embed.weight"])

    def test_load_state_dict__other_architecture(self) -> None:
        checkpoint = _create_model().state_dict()
        checkpoint["tgt_embed.weight"] = torch.zeros(7, 16)

        with pytest.raises(RuntimeError, match="tgt_embed"):
            _create_model().load_state_dict(checkpoint)

    def test_forward__does_not_modify_inputs_and_weights(self) -> None:
        model = _create_model()
        feats = _create_feats(batch_size=2, image_size=(64, 64))
        feats_before = [feat.clone() for feat in feats]
        state_before = {k: v.clone() for k, v in model.state_dict().items()}

        with torch.no_grad():
            model(feats)

        for feat, feat_before in zip(feats, feats_before):
            assert torch.equal(feat, feat_before)
        for name, value in model.state_dict().items():
            assert torch.equal(value, state_before[name])

    def test_forward__convert_to_onnx_export(self) -> None:
        # The export samplers must match grid_sample on non-square features.
        model = _create_model(image_size=(64, 96)).eval()
        _randomize_heads(model)
        feats = _create_feats(batch_size=2, image_size=(64, 96))
        expected = model(feats)

        for module in model.modules():
            if isinstance(module, (PoseDeformableAttention, PoseLQE)):
                module.convert_to_onnx_export()
        output = model(feats)

        for name, value in expected.items():
            torch.testing.assert_close(output[name], value, atol=1e-4, rtol=1e-4)


class TestPoseDeformableAttention:
    def test_forward__samples_at_reference_points(self) -> None:
        # Without offsets, the output is the feature at the reference point.
        attention = PoseDeformableAttention(
            hidden_dim=2, num_levels=2, nhead=1, num_points=4
        )
        torch.nn.init.zeros_(attention.sampling_offsets.bias)
        spatial_shapes = [(4, 8), (2, 4)]
        # The feature at every location is its normalized (x, y) center.
        value = torch.cat([_centers(*shape) for shape in spatial_shapes])
        reference_points = torch.tensor([[[0.5, 0.5], [0.25, 0.75]]])

        output = attention(
            query=torch.zeros(1, 2, 2),
            reference_points=reference_points,
            value=value[None, :, None],
            spatial_shapes=spatial_shapes,
        )

        torch.testing.assert_close(output, reference_points)


def _centers(height: int, width: int) -> Tensor:
    y, x = torch.meshgrid(
        (torch.arange(height) + 0.5) / height,
        (torch.arange(width) + 0.5) / width,
        indexing="ij",
    )
    return torch.stack([x, y], dim=-1).reshape(-1, 2)
