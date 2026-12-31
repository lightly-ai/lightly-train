#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

import math

import pytest
import torch

from lightly_train._task_models.keypoint_detection_components.oks import compute_oks


def test_compute_oks() -> None:
    # The squared distance equals 2 * variance * area, only for the first keypoint.
    area, sigma = 0.25, 0.1
    distance = math.sqrt(2 * (2 * sigma) ** 2 * area)
    target_keypoints = torch.full((1, 3, 2), 0.5)
    keypoints = target_keypoints + torch.tensor([[distance, 0], [0, 0], [9, 9]])

    oks = compute_oks(
        keypoints=keypoints,
        target_keypoints=target_keypoints,
        is_labeled=torch.tensor([[1.0, 1.0, 0.0]]),
        areas=torch.tensor([area]),
        sigmas=torch.full((3,), sigma),
    )

    assert oks.tolist() == pytest.approx([(math.exp(-1) + 1) / 2], abs=1e-5)


def test_compute_oks__broadcast() -> None:
    oks = compute_oks(
        keypoints=torch.rand(2, 5, 1, 3, 2),
        target_keypoints=torch.rand(4, 3, 2),
        is_labeled=torch.ones(4, 3),
        areas=torch.rand(4) + 0.1,
        sigmas=torch.full((3,), 0.1),
    )

    assert oks.shape == (2, 5, 4)


def test_compute_oks__no_labeled_keypoints() -> None:
    oks = compute_oks(
        keypoints=torch.rand(1, 3, 2),
        target_keypoints=torch.rand(1, 3, 2),
        is_labeled=torch.zeros(1, 3),
        areas=torch.ones(1),
        sigmas=torch.full((3,), 0.1),
    )

    assert oks.tolist() == pytest.approx([1e-6])
