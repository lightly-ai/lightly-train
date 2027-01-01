#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

from collections import OrderedDict
from typing import Sequence

from torch import Tensor
from torch.nn import BatchNorm2d, Conv2d, Module, ModuleList, Sequential


class ProjectionEncoder(Module):
    """Projects each feature level to the decoder width without mixing levels.

    Parameter names match the input projections of ``HybridEncoder``.
    """

    def __init__(self, in_channels: Sequence[int], hidden_dim: int) -> None:
        super().__init__()
        self.input_proj = ModuleList(
            Sequential(
                OrderedDict(
                    conv=Conv2d(channels, hidden_dim, kernel_size=1, bias=False),
                    norm=BatchNorm2d(hidden_dim),
                )
            )
            for channels in in_channels
        )

    def forward(self, feats: Sequence[Tensor]) -> list[Tensor]:
        assert len(feats) == len(self.input_proj)
        return [proj(feat) for proj, feat in zip(self.input_proj, feats)]
