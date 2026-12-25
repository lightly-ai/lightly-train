#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

from typing import cast

from lightning_utilities.core.imports import RequirementCache
from torch import Tensor
from torchvision.transforms.v2 import functional as transforms_functional

# Antialiased bilinear resize on MPS.
TORCH_MPS_ANTIALIAS_RESIZE_AVAILABLE = RequirementCache("torch>=2.7.0")


def resize(image: Tensor, size: tuple[int, int]) -> Tensor:
    """Resizes a floating point (C, H, W) image."""
    if image.device.type == "mps" and not TORCH_MPS_ANTIALIAS_RESIZE_AVAILABLE:
        # Resize in fp32, fp16 is not supported on CPU by all torch versions.
        resized = cast(Tensor, transforms_functional.resize(image.cpu().float(), size))
        return resized.to(device=image.device, dtype=image.dtype)
    return cast(Tensor, transforms_functional.resize(image, size))


def to_expected_channels(image: Tensor, expected_channels: int) -> Tensor:
    """Expand a grayscale (C, H, W) image to ``expected_channels``.

    Raises:
        ValueError: If the image cannot be brought to the expected channel count.
    """
    if image.shape[-3] == 1 and expected_channels > 1:
        return image.expand(expected_channels, -1, -1)
    if image.shape[-3] != expected_channels:
        raise ValueError(
            f"Image has {image.shape[-3]} channels but model expects {expected_channels}."
        )
    return image
