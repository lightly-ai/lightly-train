#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

import torch

from lightly_train._task_models.ltdetr_components.denoising import DenoisingQueries
from lightly_train._task_models.oriented_object_detection_components.denoising import (
    get_oriented_denoising_queries,
)
from lightly_train._task_models.oriented_object_detection_components.targets import (
    OrientedTargets,
)


def _create_target(n: int) -> OrientedTargets:
    return OrientedTargets(
        labels=torch.arange(n),
        boxes=torch.tensor([[0.5, 0.5, 0.2, 0.1, 0.3]]).repeat(n, 1),
    )


def _create_queries(
    targets: list[OrientedTargets],
    label_noise_ratio: float = 0.0,
    box_noise_scale: float = 1.0,
    num_denoising: int = 7,
) -> DenoisingQueries:
    queries = get_oriented_denoising_queries(
        targets,
        num_classes=5,
        num_queries=2,
        num_denoising=num_denoising,
        label_noise_ratio=label_noise_ratio,
        box_noise_scale=box_noise_scale,
        image_size=(100, 200),
    )
    assert queries is not None
    return queries


def test_get_oriented_denoising_queries() -> None:
    queries = _create_queries([_create_target(3), _create_target(1)])

    # 2 groups with 3 positives and 3 negatives.
    assert queries.meta["dn_num_group"] == 2
    assert queries.meta["dn_num_split"] == [12, 2]
    assert queries.labels[0].tolist() == [0, 1, 2] * 4
    assert queries.labels[1].tolist() == [0, 5, 5] * 4
    positive_idx = [index.tolist() for index in queries.meta["dn_positive_idx"]]
    assert positive_idx == [[0, 1, 2, 6, 7, 8], [0, 6]]


def test_get_oriented_denoising_queries__box_noise() -> None:
    queries = _create_queries([_create_target(5)], num_denoising=1000)

    difference = (
        queries.boxes_unact.sigmoid()[0] - torch.tensor([0.5, 0.5, 0.2, 0.1, 0.3])
    ).abs()
    # Maximum change of the positives. The height is half of the width of the image, the
    # box sizes are relative to the width.
    limits = torch.tensor([0.1, 0.1, 0.1, 0.05, 0.0])
    is_negative = torch.arange(len(difference)) % 10 >= 5
    assert (difference[~is_negative] <= limits + 1e-4).all()
    assert (difference[is_negative] >= limits - 1e-4).all()
    assert (difference[is_negative] <= 2 * limits + 1e-4).all()
    assert (difference[~is_negative].amax(dim=0) >= 0.9 * limits).all()


def test_get_oriented_denoising_queries__label_noise() -> None:
    queries = _create_queries(
        [_create_target(4), _create_target(1)],
        label_noise_ratio=2.0,
        num_denoising=400,
    )

    assert set(queries.labels[0].tolist()) == {0, 1, 2, 3, 4}
    # Padding does not get a class.
    assert (queries.labels[1].reshape(-1, 4)[:, 1:] == 5).all()


def test_get_oriented_denoising_queries__attention_mask() -> None:
    queries = _create_queries([_create_target(3)])

    visible = ~queries.attn_mask
    assert visible.shape == (14, 14)
    assert visible[:6, :6].all() and visible[6:12, 6:12].all()
    assert not visible[:6, 6:12].any() and not visible[6:12, :6].any()
    assert visible[:, 12:].all()
    assert not visible[12:, :12].any()


def test_get_oriented_denoising_queries__no_targets() -> None:
    queries = _create_queries([_create_target(0), _create_target(0)])

    assert queries.labels.shape == (2, 0)
    assert queries.boxes_unact.shape == (2, 0, 5)
    assert queries.attn_mask.shape == (2, 2)
    assert not queries.attn_mask.any()
    assert queries.meta["dn_num_group"] == 0


def test_get_oriented_denoising_queries__disabled() -> None:
    queries = get_oriented_denoising_queries(
        [_create_target(1)],
        num_classes=5,
        num_queries=2,
        num_denoising=0,
        label_noise_ratio=0.5,
        box_noise_scale=1.0,
        image_size=(100, 200),
    )

    assert queries is None
