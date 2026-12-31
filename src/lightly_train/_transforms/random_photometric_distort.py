#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

import random
from typing import Any

import numpy as np
from albumentations import (
    ChannelShuffle,
    ColorJitter,
    ImageOnlyTransform,
)

from lightly_train._transforms.random_order import RandomOrder
from lightly_train.types import NDArrayImage


class RandomPhotometricDistort(ImageOnlyTransform):  # type: ignore[misc]
    def __init__(
        self,
        brightness: tuple[float, float],
        contrast: tuple[float, float],
        saturation: tuple[float, float],
        hue: tuple[float, float],
        p: float = 0.5,
        channel_shuffle: bool = True,
    ):
        """
        Apply random photometric distortions to an image.

        This transform is meant to correspond to the RandomPhotometricDistort from
        the torchvision v2 transforms.

        Args:
            brightness:
                Tuple (min, max) from which to uniformly sample brightness adjustment
                factor. Should be non-negative.
            contrast:
                Tuple (min, max) from which to uniformly sample contrast adjustment
                factor. Should be non-negative.
            saturation:
                Tuple (min, max) from which to uniformly sample saturation adjustment
                factor. Should be non-negative.
            hue:
                Tuple (min, max) from which to uniformly sample hue adjustment factor
                in degrees. Should respect -0.5 <= min <= max <= 0.5.
            p:
                Probability of applying the color jitter, and separately of shuffling
                the channels. Should be in (0, 1].
            channel_shuffle:
                Whether to shuffle the channels.
        """
        # The pipeline should always be applied and the probability of application
        # should be handled in the subtransforms.
        super().__init__(p=1.0)
        self.brightness = brightness
        self.contrast = contrast
        self.saturation = saturation
        self.hue = hue
        self.channel_shuffle = channel_shuffle

        if any(b < 0 for b in brightness):
            raise ValueError(
                f"Brightness values must be non-negative, got {brightness}."
            )
        if any(c < 0 for c in contrast):
            raise ValueError(f"Contrast values must be non-negative, got {contrast}.")

        if any(s < 0 for s in saturation):
            raise ValueError(
                f"Saturation values must be non-negative, got {saturation}."
            )

        if any(-0.5 > h or h > 0.5 for h in hue) or hue[0] > hue[1]:
            raise ValueError(
                f"Hue values must respect -0.5 <= min <= max <= 0.5, got {hue}."
            )
        if not 0 < p <= 1:
            raise ValueError(f"Probability must be in (0, 1], got {p}.")

        transforms = [
            ColorJitter(
                brightness=self.brightness,
                contrast=self.contrast,
                saturation=self.saturation,
                hue=self.hue,
                p=p,
            )
        ]
        if channel_shuffle:
            # TODO: Lionel (09/25): This might be stronger augmentation than in
            # torchvision. Verify influence on performance.
            transforms.append(ChannelShuffle(p=p))
        self.transform = RandomOrder(transforms)

    def set_random_state(
        self, random_generator: np.random.Generator, py_random: random.Random
    ) -> None:
        super().set_random_state(random_generator, py_random)
        # Albumentations doesn't know about the nested transform.
        self.transform.set_random_state(random_generator, py_random)

    def apply(self, img: NDArrayImage, **params: dict[str, Any]) -> NDArrayImage:
        """Apply the random photometric distort transform to the image.

        Args:
            img: Input image as numpy array with shape (H, W, C).

        Returns:
            Transformed image as numpy array with shape (H, W, C).
        """
        out = self.transform(image=img)["image"]
        return out  # type: ignore[no-any-return]
