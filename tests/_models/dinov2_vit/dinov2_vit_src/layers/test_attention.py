#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

import torch

from lightly_train._models.dinov2_vit.dinov2_vit_src.layers.attention import Attention


class TestAttention:
    def test_forward(self) -> None:
        torch.manual_seed(0)
        attention = Attention(dim=12, num_heads=3, qkv_bias=True)
        x = torch.randn(2, 5, 12)

        q, k, v = attention.qkv(x).reshape(2, 5, 3, 3, 4).permute(2, 0, 3, 1, 4)
        weights = (q @ k.transpose(-2, -1) / 4**0.5).softmax(dim=-1)
        expected = attention.proj((weights @ v).transpose(1, 2).reshape(2, 5, 12))

        torch.testing.assert_close(attention(x), expected)

    def test_forward__dropout(self) -> None:
        torch.manual_seed(0)
        attention = Attention(dim=12, num_heads=3, attn_drop=0.5)
        x = torch.randn(2, 5, 12)

        assert not torch.equal(attention(x), attention(x))
        attention.eval()
        torch.testing.assert_close(attention(x), attention(x))
