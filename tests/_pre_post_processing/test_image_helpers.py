#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

import pytest
import torch

from lightly_train._pre_post_processing import image_helpers


def test_resize() -> None:
    assert image_helpers.resize(torch.rand(3, 10, 20), size=(4, 6)).shape == (3, 4, 6)


def test_to_expected_channels__expands_grayscale() -> None:
    image = torch.rand(1, 4, 4)
    output = image_helpers.to_expected_channels(image, expected_channels=3)
    torch.testing.assert_close(output, image.repeat(3, 1, 1))


def test_to_expected_channels__mismatch() -> None:
    with pytest.raises(ValueError, match="Image has 2 channels but model expects 3."):
        image_helpers.to_expected_channels(torch.rand(2, 4, 4), expected_channels=3)
