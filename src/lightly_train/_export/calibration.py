#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from lightly_train._data import file_helpers
from lightly_train.types import ImageFilename, PathLike

MAX_CALIBRATION_IMAGES = 300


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
