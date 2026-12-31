#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
import copy

import pytest
import torch
from lightly.transforms.utils import IMAGENET_NORMALIZE

from lightly_train._models.dinov2_vit.dinov2_vit import DINOv2ViTModelWrapper
from lightly_train._models.dinov2_vit.dinov2_vit_package import DINOv2ViTPackage
from lightly_train._models.dinov2_vit.dinov2_vit_src.layers.drop_path import DropPath
from lightly_train._models.dinov2_vit.dinov2_vit_src.models.vision_transformer import (
    vit_small,
)


class TestDINOv2ViTModelWrapper:
    def test_init(self) -> None:
        model = vit_small()
        feature_extractor = DINOv2ViTModelWrapper(model=model)

        for name, param in feature_extractor.named_parameters():
            assert param.requires_grad, name

        for name, module in feature_extractor.named_modules():
            assert module.training, name

    def test_feature_dim(self) -> None:
        model = vit_small()
        feature_extractor = DINOv2ViTModelWrapper(model=model)

        assert feature_extractor.feature_dim() == 384

    def test_forward_features(self) -> None:
        model = vit_small()
        feature_extractor = DINOv2ViTModelWrapper(model=model)

        x = torch.rand(1, 3, 224, 224)
        collated_masks = torch.rand(1, 14 * 14) > 0.5

        feats_cls = feature_extractor.forward_features(x)
        assert feats_cls["features"].shape == (1, 384, 14, 14)
        assert feats_cls["cls_token"].shape == (1, 384)

        feats_cls_masked = feature_extractor.forward_features(x, masks=collated_masks)
        assert not torch.allclose(
            feats_cls["features"], feats_cls_masked["features"], atol=1e-6
        )
        assert not torch.allclose(
            feats_cls["cls_token"], feats_cls_masked["cls_token"], atol=1e-6
        )

    def test_forward_features__tipsv2_reverses_imagenet_normalization(self) -> None:
        model = vit_small(input_normalization="none")
        feature_extractor = DINOv2ViTModelWrapper(model=model)
        image = torch.rand(1, 3, 224, 224)
        mean = torch.tensor(IMAGENET_NORMALIZE["mean"]).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_NORMALIZE["std"]).view(1, 3, 1, 1)
        inputs: list[torch.Tensor] = []

        handle = model.register_forward_pre_hook(
            lambda _, args: inputs.append(args[0].detach().clone())
        )
        try:
            feature_extractor.forward_features((image - mean) / std)
        finally:
            handle.remove()

        assert torch.allclose(inputs[0], image, rtol=0.0, atol=1e-6)

    def test_forward_features__dinov2_keeps_imagenet_normalization(self) -> None:
        model = vit_small()
        feature_extractor = DINOv2ViTModelWrapper(model=model)
        image = torch.rand(1, 3, 224, 224)
        inputs: list[torch.Tensor] = []

        handle = model.register_forward_pre_hook(
            lambda _, args: inputs.append(args[0].detach().clone())
        )
        try:
            feature_extractor.forward_features(image)
        finally:
            handle.remove()

        assert torch.equal(inputs[0], image)

    def test_forward_features__mask_token_has_grad(self) -> None:
        # DDP fails if a trainable parameter gets no gradient.
        model = vit_small()
        feature_extractor = DINOv2ViTModelWrapper(model=model)

        features = feature_extractor.forward_features(torch.rand(1, 3, 224, 224))
        features["features"].sum().backward()  # type: ignore[no-untyped-call]

        assert model.mask_token.grad is not None
        assert torch.all(model.mask_token.grad == 0)

    def test_forward_pool(self) -> None:
        model = vit_small()
        feature_extractor = DINOv2ViTModelWrapper(model=model)

        x = torch.rand(1, 384, 14, 14)
        x_cls = torch.rand(1, 384)
        pooled_features = feature_extractor.forward_pool(
            {"features": x, "cls_token": x_cls}
        )["pooled_features"]
        print(pooled_features.shape)
        assert pooled_features.shape == (1, 384, 1, 1)

    def test_get_model(self) -> None:
        model = vit_small()
        extractor = DINOv2ViTModelWrapper(model=model)
        assert extractor.get_model() is model

    @pytest.mark.parametrize(
        "model_name",
        ["_vittest14"],
    )
    def test_make_teacher(self, model_name: str) -> None:
        student = DINOv2ViTPackage.get_model(model_name)
        feature_extractor = DINOv2ViTModelWrapper(model=copy.deepcopy(student))
        feature_extractor.make_teacher()
        teacher = feature_extractor.get_model()

        #  Ensure models are the same expect for the drop paths
        assert len(list(student.parameters())) == len(list(teacher.parameters()))
        for (name_student, param_student), (name_teacher, param_student) in zip(
            student.named_parameters(), teacher.named_parameters()
        ):
            assert name_student == name_teacher
            assert param_student.dtype == param_student.dtype
            assert param_student.requires_grad == param_student.requires_grad
            assert torch.allclose(param_student, param_student, rtol=1e-3, atol=1e-4)

        for student_block, teacher_block in zip(student.blocks, teacher.blocks):
            assert isinstance(student_block.drop_path1, DropPath)
            assert isinstance(student_block.drop_path2, DropPath)
            assert student_block.sample_drop_ratio > 0.0  # type: ignore[operator]
            assert isinstance(teacher_block.drop_path1, torch.nn.Identity)
            assert isinstance(teacher_block.drop_path2, torch.nn.Identity)
            assert teacher_block.sample_drop_ratio == 0.0  # type: ignore[operator]

    def test__device(self) -> None:
        # If this test fails it means the wrapped model doesn't move all required
        # modules to the correct device. This happens if not all required modules
        # are registered as attributes of the class.
        model = vit_small()
        wrapped_model = DINOv2ViTModelWrapper(model=model)
        wrapped_model.to("meta")
        wrapped_model.forward_features(torch.rand(1, 3, 224, 224, device="meta"))
