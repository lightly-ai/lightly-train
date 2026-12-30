#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pytest
import torch

from lightly_train._models.dinov3.dinov3_convnext import DINOv3VConvNeXtModelWrapper
from lightly_train._models.dinov3.dinov3_package import (
    MODEL_NAME_TO_INFO,
    DINOv3Package,
    _resolve_patch_size,
)
from lightly_train._models.dinov3.dinov3_src.hub import backbones
from lightly_train._models.dinov3.dinov3_src.models.convnext import ConvNeXt
from lightly_train._models.dinov3.dinov3_src.models.vision_transformer import (
    DinoVisionTransformer,
)
from lightly_train._models.dinov3.dinov3_vit import DINOv3ViTModelWrapper

from ...helpers import DummyCustomModel


class TestDINOv3Package:
    @pytest.mark.parametrize(
        "model_name, listed",
        [
            # Test models are not listed.
            ("dinov3/_vittest16", False),
            ("dinov3/_convnexttest", False),
            # Tiny models (Lightly).
            ("dinov3/vitt16", True),
            ("dinov3/vitt16plus", True),
            ("dinov3/vitt16-distillationv1", True),
            ("dinov3/vitt16plus-distillationv1", True),
            ("dinov3/vitt16-notpretrained", True),
            ("dinov3/vitt16plus-notpretrained", True),
            # ViT models (Meta).
            ("dinov3/vits16", True),
            ("dinov3/vits16-notpretrained", True),
            ("dinov3/vits16plus", True),
            ("dinov3/vitb16", True),
            ("dinov3/vitb16-notpretrained", True),
            ("dinov3/vitl16", True),
            ("dinov3/vitl16-notpretrained", True),
            ("dinov3/vitl16-sat493m", True),
            ("dinov3/vith16plus", True),
            ("dinov3/vit7b16", True),
            ("dinov3/vit7b16-sat493m", True),
            # ConvNeXt models (Meta).
            ("dinov3/convnext-tiny", True),
            ("dinov3/convnext-tiny-notpretrained", True),
            ("dinov3/convnext-small", True),
            ("dinov3/convnext-small-notpretrained", True),
            ("dinov3/convnext-base", True),
            ("dinov3/convnext-base-notpretrained", True),
            ("dinov3/convnext-large", True),
            ("dinov3/convnext-large-notpretrained", True),
            # LingBot Vision models (Robbyant).
            ("dinov3/vits16-lingbot", True),
            ("dinov3/vitb16-lingbot", True),
            ("dinov3/vitl16-lingbot", True),
        ],
    )
    def test_list_model_names(self, model_name: str, listed: bool) -> None:
        model_names = DINOv3Package.list_model_names()
        assert (model_name in model_names) is listed

    def test_is_supported_model__vit_true(self) -> None:
        model = backbones._dinov3_vit_test()
        assert DINOv3Package.is_supported_model(model)

    def test_is_supported_model__convnext_true(self) -> None:
        model = backbones._dinov3_convnext_test()
        assert DINOv3Package.is_supported_model(model)

    def test_is_supported_model__wrapped_vit_true(self) -> None:
        model = DINOv3ViTModelWrapper(backbones._dinov3_vit_test())
        assert DINOv3Package.is_supported_model(model)

    def test_is_supported_model__wrapped_convnext_true(self) -> None:
        model = DINOv3VConvNeXtModelWrapper(backbones._dinov3_convnext_test())
        assert DINOv3Package.is_supported_model(model)

    def test_is_supported_model__model_false(self) -> None:
        model = DummyCustomModel().get_model()
        assert not DINOv3Package.is_supported_model(model)

    def test_is_supported_model__wrapped_model_false(self) -> None:
        model = DummyCustomModel()
        assert not DINOv3Package.is_supported_model(model)

    def test_get_model__vit(self) -> None:
        model = DINOv3Package.get_model("_vittest16")
        assert isinstance(model, DinoVisionTransformer)

    def test_get_model__convnext(self) -> None:
        model = DINOv3Package.get_model("_convnexttest")
        assert isinstance(model, ConvNeXt)

    @pytest.mark.parametrize(
        "model_name",
        [
            "vitt16-notpretrained",
            "vitt16plus-notpretrained",
            "vits16-notpretrained",
            "vitb16-notpretrained",
            "vitl16-notpretrained",
            "convnext-tiny-notpretrained",
            "convnext-small-notpretrained",
            "convnext-base-notpretrained",
            "convnext-large-notpretrained",
        ],
    )
    def test_get_model__notpretrained_has_no_weights_url(self, model_name: str) -> None:
        # Regression test for https://github.com/lightly-ai/lightly-train/issues/933:
        # every "-notpretrained" entry must have no default weights to download and
        # must build successfully with a randomly initialized backbone.
        assert MODEL_NAME_TO_INFO[model_name]["default_weights"] is None
        model = DINOv3Package.get_model(model_name)
        assert isinstance(model, (DinoVisionTransformer, ConvNeXt))

    @pytest.mark.parametrize("model_name", ["vitl16-sat493m", "vit7b16-sat493m"])
    @pytest.mark.parametrize(
        "model_args, expected",
        [({}, False), ({"untie_global_and_local_cls_norm": True}, True)],
    )
    def test_get_model__sat493m_local_cls_norm(
        self, model_name: str, model_args: dict[str, Any], expected: bool
    ) -> None:
        # Unused parameters break multi-GPU fine-tuning, so the layer is opt-in.
        model = DINOv3Package.get_model(
            model_name, model_args={"device": "meta", **model_args}, load_weights=False
        )
        assert isinstance(model, DinoVisionTransformer)
        assert (model.local_cls_norm is not None) == expected

    @pytest.mark.parametrize("untie", [False, True])
    def test_get_model__sat493m_weights(self, tmp_path: Path, untie: bool) -> None:
        # Regression test for https://github.com/lightly-ai/lightly-train/issues/289.
        small_args: dict[str, Any] = {"embed_dim": 64, "depth": 1, "num_heads": 4}
        source = DinoVisionTransformer(
            patch_size=16,
            layerscale_init=1.0e-05,
            n_storage_tokens=4,
            mask_k_bias=True,
            untie_global_and_local_cls_norm=True,
            **small_args,
        )
        source.init_weights()  # type: ignore[no-untyped-call]
        torch.nn.init.normal_(source.local_cls_norm.weight)
        weights = tmp_path / "weights.pth"
        torch.save(source.state_dict(), weights)

        with pytest.MonkeyPatch.context() as mp:
            make_vit = backbones._make_dinov3_vit
            mp.setattr(
                backbones,
                "_make_dinov3_vit",
                lambda **kwargs: make_vit(**{**kwargs, **small_args}),
            )
            model = DINOv3Package.get_model(
                "vitl16-sat493m",
                model_args={
                    "weights": str(weights),
                    "untie_global_and_local_cls_norm": untie,
                },
            )

        assert isinstance(model, DinoVisionTransformer)
        if untie:
            torch.testing.assert_close(
                model.local_cls_norm.weight, source.local_cls_norm.weight
            )
        else:
            assert model.local_cls_norm is None

    @pytest.mark.parametrize("model_name", ["_vittest16", "_convnexttest"])
    def test_get_model__drop_path_rate_does_not_collide(self, model_name: str) -> None:
        # Regression: DINOv3 builders hardcode drop_path_rate; passing it in model_args
        # must not raise "got multiple values for keyword argument 'drop_path_rate'".
        model = DINOv3Package.get_model(
            model_name, model_args={"drop_path_rate": 0.0}, load_weights=False
        )
        assert isinstance(model, (DinoVisionTransformer, ConvNeXt))

    def test_get_model_wrapper__vit(self) -> None:
        model = backbones._dinov3_vit_test()
        model_wrapper = DINOv3Package.get_model_wrapper(model=model)
        assert isinstance(model_wrapper, DINOv3ViTModelWrapper)

    def test_get_model_wrapper__convnext(self) -> None:
        model = backbones._dinov3_convnext_test()
        model_wrapper = DINOv3Package.get_model_wrapper(model=model)
        assert isinstance(model_wrapper, DINOv3VConvNeXtModelWrapper)

    @pytest.mark.parametrize(
        "model_name",
        ["_vittest16", "_convnexttest"],
    )
    def test_export_model__model(self, model_name: str, tmp_path: Path) -> None:
        model = DINOv3Package.get_model(model_name)
        out_path = tmp_path / "model.pt"
        DINOv3Package.export_model(model=model, out=out_path, log_example=False)

        model_exported = DINOv3Package.get_model(model_name)
        model_exported.load_state_dict(torch.load(out_path, weights_only=True))

        assert len(list(model.parameters())) == len(list(model_exported.parameters()))
        for (name, param), (name_exp, param_exp) in zip(
            model.named_parameters(), model_exported.named_parameters()
        ):
            assert name == name_exp
            assert param.dtype == param_exp.dtype
            assert param.requires_grad == param_exp.requires_grad
            assert torch.allclose(param, param_exp, rtol=1e-3, atol=1e-4)

    @pytest.mark.parametrize(
        "model_name",
        ["_vittest16", "_convnexttest"],
    )
    def test_export_model__wrapped_model(self, model_name: str, tmp_path: Path) -> None:
        model = DINOv3Package.get_model(model_name=model_name)
        wrapped_model: DINOv3ViTModelWrapper | DINOv3VConvNeXtModelWrapper
        if isinstance(model, ConvNeXt):
            wrapped_model = DINOv3VConvNeXtModelWrapper(model=model)
        else:
            wrapped_model = DINOv3ViTModelWrapper(model=model)
        out_path = tmp_path / "model.pt"
        DINOv3Package.export_model(model=wrapped_model, out=out_path, log_example=False)

        model_exported = DINOv3Package.get_model(model_name=model_name)
        model_exported.load_state_dict(torch.load(out_path, weights_only=True))

        assert len(list(model.parameters())) == len(list(model_exported.parameters()))
        for (name, param), (name_exp, param_exp) in zip(
            model.named_parameters(), model_exported.named_parameters()
        ):
            assert name == name_exp
            assert param.dtype == param_exp.dtype
            assert param.requires_grad == param_exp.requires_grad
            assert torch.allclose(param, param_exp, rtol=1e-3, atol=1e-4)

    def test_export_model__unsupported_model(self, tmp_path: Path) -> None:
        model = DummyCustomModel().get_model()
        out_path = tmp_path / "model.pt"
        with pytest.raises(ValueError):
            DINOv3Package.export_model(model=model, out=out_path)

    def test_export_model__log_example_format(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Test that the log example shows the correct model name format (without prefix)."""
        model = DINOv3Package.get_model("_vittest16")
        out_path = tmp_path / "model.pt"
        with caplog.at_level(logging.INFO):
            DINOv3Package.export_model(model=model, out=out_path, log_example=True)

        log_output = caplog.text
        # The log should show a format without the 'dinov3/' prefix
        assert "get_model('<XYZ>')" in log_output
        assert "get_model('dinov3/" not in log_output

    @pytest.mark.parametrize("model_name, patch_size", [("vitt16", 41), ("vitt32", 32)])
    def test_get_model__patch_size_arg_gets_precedence_over_model_name(
        self, model_name: str, patch_size: int
    ) -> None:
        model = DINOv3Package.get_model(
            model_name, model_args={"patch_size": patch_size}, load_weights=False
        )

        assert model.patch_size == patch_size

    @pytest.mark.parametrize(
        "patch_size, args, expected_args, expected_warning",
        [
            (None, {}, {}, None),
            ("16", {}, {"patch_size": 16}, None),
            ("16", {"patch_size": None}, {"patch_size": 16}, None),
            (
                "16",
                {"patch_size": 41},
                {"patch_size": 41},
                "Patch size from model name 16 got overwritten by patch size argument 41",
            ),
        ],
    )
    def test_resolve_patch_size(
        self,
        patch_size: str | None,
        args: dict[str, int | None],
        expected_args: dict[str, int],
        expected_warning: str | None,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        with caplog.at_level(logging.WARNING):
            _resolve_patch_size(patch_size, args)

        assert args == expected_args
        if expected_warning is None:
            assert caplog.text == ""
        else:
            assert expected_warning in caplog.text
