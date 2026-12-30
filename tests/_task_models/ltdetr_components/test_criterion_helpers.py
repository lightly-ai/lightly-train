#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

import torch

from lightly_train._task_models.ltdetr_components.criterion_helpers import (
    get_union_indices,
)


def test_get_union_indices() -> None:
    def indices(pairs: list[tuple[int, int]]) -> list[tuple[torch.Tensor, ...]]:
        query_index, target_index = torch.tensor(pairs).T
        return [(query_index, target_index)]

    # Query 0 is matched with target 1 twice and with target 0 once.
    ((query_index, target_index),) = get_union_indices(
        [
            indices([(0, 0), (3, 1)]),  # type: ignore[list-item]
            indices([(0, 1), (2, 0)]),  # type: ignore[list-item]
            indices([(0, 1), (3, 0)]),  # type: ignore[list-item]
            indices([(3, 1)]),  # type: ignore[list-item]
        ]
    )

    assert dict(zip(query_index.tolist(), target_index.tolist())) == {0: 1, 2: 0, 3: 1}
