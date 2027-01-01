#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path

import torch
from torch import Tensor

from lightly_train._data import file_helpers
from lightly_train.types import ImageFilename, PathLike

MAX_CALIBRATION_IMAGES = 300
# Number of calibration images used to compare int8 models to the PyTorch model.
MAX_VERIFY_IMAGES = 4


class CalibrationMixin(ABC):
    """Provides model inputs for int8 exports."""

    @abstractmethod
    def preprocess_calibration_image(self, image: PathLike) -> dict[str, Tensor]:
        """Load an image for int8 calibration and preprocess it like in inference.

        Returns:
            Maps the model input names to float32 tensors on CPU with batch size 1.
        """

    def _get_calibration_batch(
        self, *, images: Sequence[PathLike], batch_size: int
    ) -> dict[str, Tensor]:
        inputs = [
            self.preprocess_calibration_image(images[i % len(images)])
            for i in range(batch_size)
        ]
        return {name: torch.cat([x[name] for x in inputs]) for name in inputs[0]}


def list_calibration_images(
    calibration_data: PathLike | Sequence[PathLike],
) -> list[ImageFilename]:
    """Select images for int8 calibration.

    Args:
        calibration_data:
            Path or list of paths to images and directories. Directories are searched
            recursively.

    Returns:
        At most ``MAX_CALIBRATION_IMAGES`` image paths, spread evenly over the sorted
        paths.

    Raises:
        ValueError: If a path is invalid or no images are found.
    """
    paths = (
        [calibration_data]
        if isinstance(calibration_data, (str, Path))
        else calibration_data
    )
    # The file system order is not deterministic.
    images = sorted(file_helpers.list_image_filenames_from_iterable(paths))
    if not images:
        raise ValueError(f"No images found in calibration_data: {calibration_data}")
    num_images = min(len(images), MAX_CALIBRATION_IMAGES)
    return [images[i * len(images) // num_images] for i in range(num_images)]
