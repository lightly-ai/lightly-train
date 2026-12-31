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

from lightly_train._task_models.ltdetr_components.denoising import (
    get_contrastive_denoising_queries,
)
from lightly_train._task_models.ltdetr_components.dfine_decoder import (
    DFINETransformer,
)
from lightly_train._task_models.ltdetr_components.rtdetrv2_decoder import (
    RTDETRTransformerv2,
)


def _create_targets(num_boxes: list[int]) -> list[dict[str, torch.Tensor]]:
    return [
        {"boxes": torch.full((n, 4), 0.5), "labels": torch.ones(n, dtype=torch.int64)}
        for n in num_boxes
    ]


def test_get_contrastive_denoising_queries() -> None:
    denoising = get_contrastive_denoising_queries(
        targets=_create_targets([2, 1]),
        num_classes=3,
        num_queries=5,
        num_denoising=4,
        label_noise_ratio=0.0,
    )

    assert denoising is not None
    # 2 groups with 2 positive and 2 negative queries each.
    assert denoising.labels.tolist() == [[1] * 8, [1, 3] * 4]
    assert denoising.boxes_unact.shape == (2, 8, 4)
    assert denoising.attn_mask.shape == (13, 13)
    # Matching queries cannot attend to denoising queries.
    assert denoising.attn_mask[8:, :8].all()
    assert not denoising.attn_mask[8:, 8:].any()
    # Denoising groups cannot attend to each other.
    assert denoising.attn_mask[:4, 4:8].all()
    assert denoising.attn_mask[4:8, :4].all()
    assert denoising.meta["dn_num_split"] == [8, 5]
    assert denoising.meta["dn_num_group"] == 2


@pytest.mark.parametrize(
    "num_boxes, num_denoising, num_groups",
    [
        pytest.param([0, 1], 3, 3, id="one_box"),
        pytest.param([0, 1, 3], 10, 3, id="uneven"),
        pytest.param([5, 2], 4, 1, id="more_boxes_than_denoising_queries"),
    ],
)
def test_get_contrastive_denoising_queries__attn_mask(
    num_boxes: list[int], num_denoising: int, num_groups: int
) -> None:
    denoising = get_contrastive_denoising_queries(
        targets=_create_targets(num_boxes),
        num_classes=3,
        num_queries=2,
        num_denoising=num_denoising,
    )

    assert denoising is not None
    group_size = 2 * max(num_boxes)
    # Matching queries have no group.
    groups = [i // group_size for i in range(num_groups * group_size)] + [None, None]
    # A query is blocked from the denoising queries of all other groups. Denoising
    # queries can attend to the matching queries.
    expected = [
        [key is not None and key != query for key in groups] for query in groups
    ]
    assert denoising.attn_mask.tolist() == expected


def test_get_contrastive_denoising_queries__no_boxes() -> None:
    denoising = get_contrastive_denoising_queries(
        targets=_create_targets([0, 0]), num_classes=3, num_queries=5, num_denoising=4
    )

    assert denoising is not None
    assert denoising.labels.shape == (2, 0)
    assert denoising.attn_mask.shape == (5, 5)


def test_get_contrastive_denoising_queries__disabled() -> None:
    denoising = get_contrastive_denoising_queries(
        targets=_create_targets([1]), num_classes=3, num_queries=5, num_denoising=0
    )

    assert denoising is None


@pytest.mark.parametrize("decoder_class", [DFINETransformer, RTDETRTransformerv2])
@pytest.mark.parametrize("use_denoising", [True, False])
def test_decoder__denoising_queries(
    decoder_class: type[DFINETransformer] | type[RTDETRTransformerv2],
    use_denoising: bool,
) -> None:
    decoder = decoder_class(
        num_classes=3,
        hidden_dim=32,
        num_queries=5,
        feat_channels=[32],
        feat_strides=[8],
        num_levels=1,
        nhead=4,
        num_layers=2,
        dim_feedforward=64,
        num_denoising=4,
    ).train()
    denoising = None
    if use_denoising:
        denoising = get_contrastive_denoising_queries(
            targets=_create_targets([2, 1]),
            num_classes=3,
            num_queries=5,
            num_denoising=4,
        )

    outputs = decoder([torch.rand(2, 32, 8, 8)], denoising=denoising)

    # Denoising queries are split off from the matching queries.
    assert outputs["pred_logits"].shape == (2, 5, 3)
    assert ("dn_meta" in outputs) == use_denoising
