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


@pytest.mark.parametrize("num_targets", [0, 1, 40, 80])
def test_get_union_indices__matches_reference(num_targets: int) -> None:
    torch.manual_seed(0)
    num_queries = 50
    heads = [
        [
            (
                torch.randperm(num_queries)[:num_targets].sort()[0],
                torch.randperm(num_targets)[:num_queries],
            )
        ]
        for _ in range(6)
    ]
    # Let two heads agree, so that some pairs are more common than others.
    heads[-1] = heads[0]

    ((query_index, target_index),) = get_union_indices(heads)

    assert query_index.dtype == target_index.dtype == torch.long
    expected = _get_union_reference([head[0] for head in heads])
    assert list(zip(query_index.tolist(), target_index.tolist())) == expected


def _get_union_reference(
    indices: list[tuple[Tensor, Tensor]],
) -> list[tuple[int, int]]:
    """Returns the most common pair of every query, ties in ascending order."""
    pairs = [pair for q, t in indices for pair in zip(q.tolist(), t.tolist())]
    union: dict[int, int] = {}
    for query, target in sorted(
        set(pairs), key=lambda pair: (-pairs.count(pair), pair)
    ):
        union.setdefault(query, target)
    return list(union.items())
