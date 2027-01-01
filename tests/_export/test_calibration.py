#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

from pathlib import Path

import pytest

from lightly_train._export import calibration


def _touch(path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()
    return str(path)


def test_list_calibration_images__directory(tmp_path: Path) -> None:
    images = [_touch(tmp_path / name) for name in ("b/1.jpg", "a.png", "b/c/0.jpg")]
    _touch(tmp_path / "labels.txt")

    assert calibration.list_calibration_images(tmp_path) == sorted(images)
    assert calibration.list_calibration_images(str(tmp_path)) == sorted(images)


def test_list_calibration_images__files_and_directories(tmp_path: Path) -> None:
    image = _touch(tmp_path / "z.jpg")
    dir_image = _touch(tmp_path / "dir" / "0.jpg")

    assert calibration.list_calibration_images([image, tmp_path / "dir"]) == [
        dir_image,
        image,
    ]


def test_list_calibration_images__evenly_spaced(tmp_path: Path) -> None:
    images = [_touch(tmp_path / f"{i:04d}.jpg") for i in range(750)]

    selected = calibration.list_calibration_images(tmp_path)

    assert len(selected) == calibration.MAX_CALIBRATION_IMAGES == 300
    assert selected[:4] == [images[0], images[2], images[5], images[7]]
    assert selected[-1] == images[747]


def test_list_calibration_images__no_images(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="No images found in calibration_data"):
        calibration.list_calibration_images(tmp_path)


def test_list_calibration_images__invalid_path(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Invalid path"):
        calibration.list_calibration_images(tmp_path / "missing")


@pytest.mark.parametrize(
    "precision, calibration_data, float_modules, match",
    [
        ("int4", None, None, "Invalid precision 'int4'"),
        ("int8", None, None, "requires calibration_data"),
        ("fp16", "images", None, "calibration_data is only supported"),
        ("fp32", None, ["decoder"], "float_modules is only supported"),
    ],
)
def test_check_int8_args__invalid(
    precision: str,
    calibration_data: str | None,
    float_modules: list[str] | None,
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        calibration.check_int8_args(
            precision=precision,
            calibration_data=calibration_data,
            float_modules=float_modules,
        )


def test_match_module_ops() -> None:
    op_modules = {"a": ["decoder", "decoder.head"], "b": ["encoder.0"], "c": []}
    assert calibration.match_module_ops(
        op_modules=op_modules, module_names=["decoder", "enc*.0"]
    ) == ["a", "b"]
    # Must not match a part of the module name.
    with pytest.raises(ValueError, match="No operations found for module 'dec'"):
        calibration.match_module_ops(op_modules=op_modules, module_names=["dec"])
