#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

import fnmatch
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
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


def check_int8_args(
    *,
    precision: str,
    calibration_data: PathLike | Sequence[PathLike] | None,
    float_modules: Sequence[str] | None,
) -> None:
    """Raise a ValueError if the int8 arguments do not match the precision."""
    if precision not in ("fp32", "fp16", "int8"):
        raise ValueError(
            f"Invalid precision '{precision}'. Must be one of 'fp32', 'fp16', 'int8'."
        )
    if precision == "int8":
        if calibration_data is None:
            raise ValueError("precision 'int8' requires calibration_data.")
        return
    for name, value in (
        ("calibration_data", calibration_data),
        ("float_modules", float_modules),
    ):
        if value is not None:
            raise ValueError(
                f"{name} is only supported for precision 'int8', got precision "
                f"'{precision}'."
            )


def match_module_ops(
    *, op_modules: Mapping[str, Sequence[str]], module_names: Sequence[str]
) -> list[str]:
    """Return the names of all operations that belong to the given modules.

    Args:
        op_modules:
            Names of the modules that each operation belongs to.
        module_names:
            Names of the modules to match. Supports "*".

    Raises:
        ValueError: If a module has no operations.
    """
    matches = []
    for module_name in module_names:
        module_matches = [
            op_name
            for op_name, names in op_modules.items()
            if any(
                fnmatch.fnmatchcase(name, pattern)
                for name in names
                for pattern in (module_name, f"{module_name}.*")
            )
        ]
        if not module_matches:
            raise ValueError(f"No operations found for module '{module_name}'.")
        matches.extend(module_matches)
    return matches
