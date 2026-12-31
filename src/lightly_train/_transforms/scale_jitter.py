#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from albumentations import Resize
from albumentations.core.transforms_interface import DualTransform
from torchvision.transforms import InterpolationMode, v2

from lightly_train.types import NDArrayBBoxes, NDArrayImage, NDArrayMask


def generate_discrete_sizes(
    sizes: Sequence[tuple[int, int]] | None = None,
    target_size: tuple[int, int] | None = None,
    scale_range: tuple[float, float] | None = None,
    num_scales: int | None = None,
    divisible_by: int | None = None,
) -> list[tuple[int, int]]:
    if sizes is not None and any(
        [s is not None for s in [target_size, scale_range, num_scales]]
    ):
        raise ValueError(
            "If sizes is provided, target_size, scale_range, num_scales must be None."
        )
    if sizes is None and any(
        [s is None for s in [target_size, scale_range, num_scales]]
    ):
        raise ValueError(
            "If sizes is not provided, target_size, scale_range and num_scales must be provided."
        )

    if not sizes:
        assert target_size is not None
        assert scale_range is not None
        assert num_scales is not None

        factors = np.linspace(start=scale_range[0], stop=scale_range[1], num=num_scales)
        heights = (factors * target_size[0]).astype(np.int64)
        widths = (factors * target_size[1]).astype(np.int64)
    else:
        heights = np.array([s[0] for s in sizes], dtype=np.int64)
        widths = np.array([s[1] for s in sizes], dtype=np.int64)

    if divisible_by is not None:
        heights = (np.round(heights / divisible_by) * divisible_by).astype(np.int64)
        widths = (np.round(widths / divisible_by) * divisible_by).astype(np.int64)

    return [(int(h), int(w)) for h, w in zip(heights, widths)]


class ScaleJitter(DualTransform):  # type: ignore[misc]
    def __init__(
        self,
        *,
        sizes: Sequence[tuple[int, int]] | None,
        target_size: tuple[int, int] | None = None,
        scale_range: tuple[float, float] | None = None,
        num_scales: int | None = None,
        divisible_by: int | None = None,
        always_apply: bool = False,
        p: float = 1.0,
    ):
        self._init_arg_names = tuple(
            key for key in locals().keys() if key not in {"self", "__class__"}
        )

        super().__init__(always_apply=always_apply, p=p)
        self.sizes = sizes
        self.target_size = target_size
        self.scale_range = scale_range
        self.num_scales = num_scales
        self.divisible_by = divisible_by

        self.heights, self.widths = zip(
            *generate_discrete_sizes(
                sizes=self.sizes,
                target_size=self.target_size,
                scale_range=self.scale_range,
                num_scales=num_scales,
                divisible_by=self.divisible_by,
            )
        )

        self.transforms = [
            Resize(height=h, width=w) for h, w in zip(self.heights, self.widths)
        ]

    def get_params(self) -> dict[str, int]:
        # Use py_random if set by Albumentations (>= 1.4.x), otherwise fall back to
        # NumPy's global RNG so that the legacy path respects seeded runs.
        if hasattr(self, "py_random"):
            idx = self.py_random.randint(0, len(self.transforms) - 1)
        else:
            idx = int(np.random.randint(0, len(self.transforms)))
        return {"idx": idx}

    def apply(self, img: NDArrayImage, idx: int, **params: Any) -> NDArrayImage:
        return self.transforms[idx].apply(img=img, **params)  # type: ignore[no-any-return]

    def apply_to_bboxes(
        self, bboxes: NDArrayBBoxes, idx: int, **params: Any
    ) -> NDArrayBBoxes:
        return self.transforms[idx].apply_to_bboxes(bboxes, **params)  # type: ignore[no-any-return]

    def apply_to_mask(self, mask: NDArrayMask, idx: int, **params: Any) -> NDArrayMask:
        return self.transforms[idx].apply_to_mask(mask, **params)  # type: ignore[no-any-return]

    # For compatibility with old Albumentations versions (1.3.1).
    def get_transform_init_args_names(self) -> tuple[str, ...]:
        return self._init_arg_names


class ShrinkLargeImages(DualTransform):  # type: ignore[misc]
    """Limit height and width of images with more than max_height * max_width pixels.

    Other images are not changed. Height and width are limited independently and never
    enlarged.
    """

    def __init__(self, *, max_height: int, max_width: int, p: float = 1.0):
        super().__init__(p=p)
        self.max_height = max_height
        self.max_width = max_width

    def apply(self, img: NDArrayImage, **params: Any) -> NDArrayImage:
        height, width = img.shape[:2]
        if height * width <= self.max_height * self.max_width:
            return img
        resize = Resize(
            height=min(height, self.max_height), width=min(width, self.max_width)
        )
        return resize.apply(img=img, **params)  # type: ignore[no-any-return]

    def apply_to_bboxes(self, bboxes: NDArrayBBoxes, **params: Any) -> NDArrayBBoxes:
        # Bounding boxes are normalized.
        return bboxes

    # For compatibility with old Albumentations versions (1.3.1).
    def get_transform_init_args_names(self) -> tuple[str, ...]:
        return ("max_height", "max_width")


class TorchVisionScaleJitter(v2.Transform):  # type: ignore
    """
    Resize an image to a random size from a list of sizes or a list of scales.

    Args:
        sizes: A list of (height, width) tuples to choose from. If provided, target_size, scale_range and num_scales must be None.
        target_size: The target size to scale from when generating sizes from scale_range. If provided, sizes must be None.
        scale_range: A tuple of (min_scale, max_scale) to generate sizes from when target_size is provided. If provided, sizes must be None.
        num_scales: The number of scales to generate between min_scale and max_scale when target_size is provided. If provided, sizes must be None.
        divisible_by: If provided, the generated sizes will be rounded to the nearest multiple of this value.
    """

    def __init__(
        self,
        *,
        sizes: Sequence[tuple[int, int]] | None = None,
        target_size: tuple[int, int] | None = None,
        scale_range: tuple[float, float] | None = None,
        num_scales: int | None = None,
        divisible_by: int | None = None,
    ) -> None:
        super().__init__()

        sizes_list = generate_discrete_sizes(
            sizes=sizes,
            target_size=target_size,
            scale_range=scale_range,
            num_scales=num_scales,
            divisible_by=divisible_by,
        )

        transforms = [
            v2.Resize(
                size=(h, w), interpolation=InterpolationMode.BICUBIC, antialias=True
            )
            for h, w in sizes_list
        ]

        self._transform = v2.RandomChoice(transforms)

    def forward(self, *inputs: Any) -> Any:
        return self._transform(*inputs)
