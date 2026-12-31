#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

import torch

from lightly_train._task_models.keypoint_detection_components.denoising import (
    get_keypoint_denoising_queries,
)
from lightly_train._task_models.keypoint_detection_components.targets import (
    KeypointTargets,
)


def _create_target(num_targets: int, num_keypoints: int = 3) -> KeypointTargets:
    return KeypointTargets(
        labels=torch.zeros(num_targets, dtype=torch.long),
        boxes=torch.full((num_targets, 4), 0.4),
        keypoints=torch.full((num_targets, num_keypoints, 2), 0.5),
        is_labeled=torch.ones(num_targets, num_keypoints),
        areas=torch.full((num_targets,), 0.1),
    )


def test_get_keypoint_denoising_queries() -> None:
    queries = get_keypoint_denoising_queries(
        targets=[_create_target(2), _create_target(0), _create_target(1)],
        sigmas=torch.full((3,), 0.1),
        num_queries=5,
        num_classes=80,
        image_size=(64, 64),
        num_denoising=6,
    )

    # 6 // 2 groups with 2 positive and 2 negative queries.
    assert queries.num_groups == 3
    assert queries.labels.shape == (3, 12)
    assert queries.reference_points.shape == (3, 12, 4, 2)
    assert queries.reference_points.min() > 0
    assert queries.reference_points.max() < 1
    assert queries.is_valid.tolist() == [
        [True] * 12,
        [False] * 12,
        [True, False] * 6,
    ]


def test_get_keypoint_denoising_queries__attn_mask() -> None:
    queries = get_keypoint_denoising_queries(
        targets=[_create_target(1)],
        sigmas=torch.full((3,), 0.1),
        num_queries=2,
        num_classes=80,
        image_size=(64, 64),
        num_denoising=2,
    )

    # Two groups with two queries each, followed by the matching queries.
    assert queries.attn_mask.int().tolist() == [
        [0, 0, 1, 1, 0, 0],
        [0, 0, 1, 1, 0, 0],
        [1, 1, 0, 0, 0, 0],
        [1, 1, 0, 0, 0, 0],
        [1, 1, 1, 1, 0, 0],
        [1, 1, 1, 1, 0, 0],
    ]


def test_get_keypoint_denoising_queries__unlabeled_keypoints_have_no_noise() -> None:
    target = _create_target(1)
    target.is_labeled[0, 1] = 0.0

    queries = get_keypoint_denoising_queries(
        targets=[target],
        sigmas=torch.full((3,), 0.1),
        num_queries=2,
        num_classes=80,
        image_size=(64, 64),
    )

    is_noised = (queries.reference_points[0, :, 1:] != 0.5).any(dim=-1)
    assert is_noised[:, [0, 2]].all()
    assert not is_noised[:, 1].any()


def test_get_keypoint_denoising_queries__label_noise() -> None:
    torch.manual_seed(0)
    queries = get_keypoint_denoising_queries(
        targets=[_create_target(1)],
        sigmas=torch.full((3,), 0.1),
        num_queries=2,
        num_classes=80,
        image_size=(64, 64),
        num_denoising=5000,
        label_noise_ratio=0.5,
    )

    # Half of the ratio, and one of 80 noised labels is correct.
    assert abs((queries.labels != 0).float().mean() - 0.25 * 79 / 80) < 0.02
    assert queries.labels.max() == 79


def test_get_keypoint_denoising_queries__box_center() -> None:
    target = _create_target(1)
    target.boxes[0] = torch.tensor([0.3, 0.6, 0.2, 0.4])

    queries = get_keypoint_denoising_queries(
        targets=[target],
        sigmas=torch.full((3,), 0.1),
        num_queries=2,
        num_classes=80,
        image_size=(64, 64),
    )

    centers = queries.reference_points[0, :, 0]
    torch.testing.assert_close(
        centers, torch.tensor([[0.3, 0.6]]).expand_as(centers), rtol=0, atol=1e-6
    )


def test_get_keypoint_denoising_queries__keypoint_noise() -> None:
    torch.manual_seed(0)
    sigmas = torch.tensor([0.025, 0.05, 0.1])
    target = _create_target(1)
    queries = get_keypoint_denoising_queries(
        targets=[target],
        sigmas=sigmas,
        num_queries=2,
        num_classes=80,
        image_size=(64, 64),
        num_denoising=5000,
    )

    offsets = queries.reference_points[0, :, 1:] - 0.5
    similarities = torch.exp(
        -offsets.square().sum(dim=-1) / (2 * (2 * sigmas).square() * target.areas)
    )
    # One target per group: positive and negative queries alternate.
    positives, negatives = similarities[0::2], similarities[1::2]
    assert positives.min() > 0.5 - 1e-3
    assert negatives.min() > 0.1 - 1e-3
    assert negatives.max() < 0.5 + 1e-3
    # Offsets point in all directions.
    assert ((offsets > 0).float().mean(dim=(0, 1)) - 0.5).abs().max() < 0.02


def test_get_keypoint_denoising_queries__no_targets() -> None:
    queries = get_keypoint_denoising_queries(
        targets=[_create_target(0), _create_target(0)],
        sigmas=torch.full((3,), 0.1),
        num_queries=2,
        num_classes=80,
        image_size=(64, 64),
    )

    assert queries.labels.shape == (2, 0)
    assert queries.reference_points.shape == (2, 0, 4, 2)
    assert queries.attn_mask.shape == (2, 2)
    assert not queries.attn_mask.any()


class TestKeypointDenoisingQueries:
    def test_get_positive_indices(self) -> None:
        queries = get_keypoint_denoising_queries(
            targets=[_create_target(3), _create_target(2)],
            sigmas=torch.full((3,), 0.1),
            num_queries=2,
            num_classes=80,
            image_size=(64, 64),
            num_denoising=6,
        )

        query_index, target_index = queries.get_positive_indices(num_targets=2)

        # Two groups with three positive and three negative queries.
        assert query_index.tolist() == [0, 1, 6, 7]
        assert target_index.tolist() == [0, 1, 0, 1]
