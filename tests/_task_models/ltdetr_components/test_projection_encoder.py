#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

import torch

from lightly_train._task_models.ltdetr_components.config import (
    LTDETRHybridEncoderConfig,
)
from lightly_train._task_models.ltdetr_components.hybrid_encoder import HybridEncoder
from lightly_train._task_models.ltdetr_components.projection_encoder import (
    ProjectionEncoder,
)


class TestProjectionEncoder:
    def test_forward__keeps_resolution_and_levels_independent(self) -> None:
        encoder = ProjectionEncoder(in_channels=[4, 6, 8], hidden_dim=16).eval()
        feats = [
            torch.randn(2, 4, 8, 8),
            torch.randn(2, 6, 4, 4),
            torch.randn(2, 8, 2, 2),
        ]
        outs = encoder(feats)
        assert [out.shape for out in outs] == [
            (2, 16, 8, 8),
            (2, 16, 4, 4),
            (2, 16, 2, 2),
        ]

        changed = encoder([feats[0], feats[1], feats[2] + 1.0])
        torch.testing.assert_close(changed[0], outs[0])
        torch.testing.assert_close(changed[1], outs[1])
        assert not torch.allclose(changed[2], outs[2])

    def test_state_dict__matches_hybrid_encoder_input_proj(self) -> None:
        config = LTDETRHybridEncoderConfig.ViTTest()
        config.resolve_auto(patch_size=16)
        hybrid = HybridEncoder(**config.model_dump())  # type: ignore[no-untyped-call]
        projection = ProjectionEncoder(
            in_channels=config.in_channels, hidden_dim=config.hidden_dim
        )
        projection.load_state_dict(
            {k: v for k, v in hybrid.state_dict().items() if k.startswith("input_proj")}
        )
