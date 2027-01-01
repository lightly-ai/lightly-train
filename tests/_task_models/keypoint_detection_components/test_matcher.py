#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

import torch

from lightly_train._task_models.keypoint_detection_components.matcher import (
    KeypointHungarianMatcher,
)
from lightly_train._task_models.keypoint_detection_components.targets import (
    KeypointTargets,
)


def _create_matcher(cost_class: float = 2.0) -> KeypointHungarianMatcher:
    return KeypointHungarianMatcher(
        sigmas=[0.1, 0.1],
        cost_class=cost_class,
        cost_keypoints=10.0,
        cost_oks=4.0,
        alpha=0.25,
        gamma=2.0,
    )


def _create_target(
    keypoints: torch.Tensor, is_labeled: torch.Tensor | None = None
) -> KeypointTargets:
    n = len(keypoints)
    return KeypointTargets(
        labels=torch.zeros(n, dtype=torch.long),
        boxes=torch.rand(n, 4),
        keypoints=keypoints,
        is_labeled=torch.ones(n, 2) if is_labeled is None else is_labeled,
        areas=torch.full((n,), 0.1),
    )


class TestKeypointHungarianMatcher:
    def test_forward__keypoints(self) -> None:
        predicted = torch.rand(2, 5, 2, 2)
        targets = [
            _create_target(predicted[0, [3, 1]]),
            _create_target(torch.zeros(0, 2, 2)),
        ]

        indices = _create_matcher()(
            {"pred_logits": torch.zeros(2, 5, 1), "pred_keypoints": predicted}, targets
        )

        assert dict(zip(*(x.tolist() for x in indices[0]))) == {3: 0, 1: 1}
        assert [len(x) for x in indices[1]] == [0, 0]

    def test_forward__class_scores(self) -> None:
        logits = torch.tensor([[[-3.0], [3.0], [0.0]]])

        ((query_index, _),) = _create_matcher()(
            {"pred_logits": logits, "pred_keypoints": torch.full((1, 3, 2, 2), 0.5)},
            [_create_target(torch.full((1, 2, 2), 0.5))],
        )

        assert query_index.tolist() == [1]

    def test_forward__ignores_unlabeled_keypoints(self) -> None:
        predicted = torch.tensor([[[[0.5, 0.5], [0.9, 0.9]], [[0.6, 0.6], [0.1, 0.1]]]])

        ((query_index, _),) = _create_matcher()(
            {"pred_logits": torch.zeros(1, 2, 1), "pred_keypoints": predicted},
            [
                _create_target(
                    torch.tensor([[[0.5, 0.5], [0.0, 0.0]]]),
                    is_labeled=torch.tensor([[1.0, 0.0]]),
                )
            ],
        )

        assert query_index.tolist() == [0]

    def test_forward__nan(self) -> None:
        predicted = torch.rand(1, 3, 2, 2)
        predicted[0, 0] = float("nan")

        ((query_index, _),) = _create_matcher()(
            {"pred_logits": torch.zeros(1, 3, 1), "pred_keypoints": predicted},
            [_create_target(predicted[0, [2]])],
        )

        assert query_index.tolist() == [2]
