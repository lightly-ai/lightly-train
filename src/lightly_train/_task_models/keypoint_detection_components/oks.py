#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

from torch import Tensor


def compute_oks(
    *,
    keypoints: Tensor,
    target_keypoints: Tensor,
    is_labeled: Tensor,
    areas: Tensor,
    sigmas: Tensor,
) -> Tensor:
    """Object keypoint similarity (OKS) as defined by COCO.

    All inputs broadcast against each other in the leading dimensions.

    Args:
        keypoints: Shape ``(..., num_keypoints, 2)``. Predicted coordinates.
        target_keypoints: Shape ``(..., num_keypoints, 2)``. Same unit as ``keypoints``.
        is_labeled: Shape ``(..., num_keypoints)``. 1.0 for labeled keypoints, else 0.0.
        areas: Shape ``(...)``. Instance areas in the squared unit of ``keypoints``.
        sigmas: Shape ``(num_keypoints,)``. Tolerance per keypoint.

    Returns:
        Tensor of shape ``(...)`` with values in [1e-6, 1].
    """
    squared_distances = (keypoints - target_keypoints).square().sum(dim=-1)
    variances = (2 * sigmas).square()
    similarities = (-squared_distances / (2 * variances * areas[..., None])).exp()
    oks: Tensor = (similarities * is_labeled).sum(dim=-1) / (
        is_labeled.sum(dim=-1) + 1e-6
    )
    return oks.clamp(min=1e-6)
