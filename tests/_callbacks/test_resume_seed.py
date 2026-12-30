#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

from unittest.mock import MagicMock

import torch

from lightly_train._callbacks.resume_seed import ResumeSeed


class TestResumeSeed:
    def test_on_load_checkpoint(self) -> None:
        callback = ResumeSeed(seed=0)
        values = []
        for step in [10, 20, 10]:
            callback.on_load_checkpoint(
                trainer=MagicMock(),
                pl_module=MagicMock(),
                checkpoint={"global_step": step},
            )
            values.append(torch.rand(1).item())
        assert values[0] != values[1]
        assert values[0] == values[2]
