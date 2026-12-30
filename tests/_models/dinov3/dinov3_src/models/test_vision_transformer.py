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
from torch import nn

from lightly_train._models.dinov3.dinov3_src.models.vision_transformer import (
    DinoVisionTransformer,
)


def _create_model(
    untie_global_and_local_cls_norm: bool, untie_cls_and_patch_norms: bool = False
) -> DinoVisionTransformer:
    model = DinoVisionTransformer(
        img_size=32,
        patch_size=16,
        embed_dim=64,
        depth=1,
        num_heads=4,
        untie_global_and_local_cls_norm=untie_global_and_local_cls_norm,
        untie_cls_and_patch_norms=untie_cls_and_patch_norms,
    )
    model.init_weights()  # type: ignore[no-untyped-call]
    for param in model.parameters():
        nn.init.normal_(param)
    return model


class TestDinoVisionTransformer:
    # The prefix of the state dict keys depends on the nesting of the model.
    @pytest.mark.parametrize("nested", [False, True])
    def test_load_state_dict__drops_local_cls_norm(self, nested: bool) -> None:
        source = _create_model(untie_global_and_local_cls_norm=True)
        target = _create_model(untie_global_and_local_cls_norm=False)
        state_dict = (nn.Sequential(source) if nested else source).state_dict()
        num_keys = len(state_dict)

        (nn.Sequential(target) if nested else target).load_state_dict(
            state_dict, strict=True
        )

        assert len(state_dict) == num_keys
        for name, value in target.state_dict().items():
            torch.testing.assert_close(value, source.state_dict()[name])

    @pytest.mark.parametrize("nested", [False, True])
    @pytest.mark.parametrize(
        "untie_cls_and_patch_norms, fallback", [(False, "norm"), (True, "cls_norm")]
    )
    def test_load_state_dict__missing_local_cls_norm(
        self, nested: bool, untie_cls_and_patch_norms: bool, fallback: str
    ) -> None:
        source = _create_model(
            untie_global_and_local_cls_norm=False,
            untie_cls_and_patch_norms=untie_cls_and_patch_norms,
        )
        target = _create_model(
            untie_global_and_local_cls_norm=True,
            untie_cls_and_patch_norms=untie_cls_and_patch_norms,
        )

        (nn.Sequential(target) if nested else target).load_state_dict(
            (nn.Sequential(source) if nested else source).state_dict(), strict=True
        )

        expected = getattr(source, fallback).state_dict()
        for name, value in target.local_cls_norm.state_dict().items():
            torch.testing.assert_close(value, expected[name])

    def test_load_state_dict__keeps_local_cls_norm(self) -> None:
        source = _create_model(untie_global_and_local_cls_norm=True)
        target = _create_model(untie_global_and_local_cls_norm=True)

        target.load_state_dict(source.state_dict(), strict=True)

        for name, value in target.state_dict().items():
            torch.testing.assert_close(value, source.state_dict()[name])

    def test_load_state_dict__other_keys_stay_strict(self) -> None:
        model = _create_model(untie_global_and_local_cls_norm=False)
        state_dict = model.state_dict()
        state_dict["unknown.weight"] = torch.zeros(1)

        with pytest.raises(RuntimeError, match="unknown.weight"):
            model.load_state_dict(state_dict, strict=True)
