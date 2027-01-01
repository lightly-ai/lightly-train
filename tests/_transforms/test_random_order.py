#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
import numpy as np
import pytest
from albumentations import ColorJitter, HorizontalFlip, Resize

from lightly_train._transforms.random_order import RandomOrder


class TestRandomOrder:
    def test__shapes(self) -> None:
        tr = RandomOrder(
            transforms=[
                Resize(32, 32, p=1.0),
                ColorJitter(brightness=0.5, contrast=0.5),
            ],
            n=2,
            p=1.0,
        )
        img = np.random.randint(0, 256, (8, 8, 3), dtype=np.uint8)
        out = tr(image=img)
        assert out["image"].shape == (32, 32, 3)

    @pytest.mark.parametrize("n", [0, 1, 2])
    def test__get_idx(self, n: int) -> None:
        tr = RandomOrder(
            transforms=[
                Resize(32, 32, p=1.0),
                ColorJitter(brightness=0.5, contrast=0.5),
            ],
            n=n,
            p=1.0,
        )
        if n == 0:
            assert set(tr._get_idx().tolist()) == set()
        elif n == 1:
            assert set(tr._get_idx().tolist()).issubset({0, 1})
        elif n == 2:
            assert set(tr._get_idx().tolist()) == {0, 1}

    def test___call____probability(self) -> None:
        tr = RandomOrder(transforms=[HorizontalFlip(p=0.5)])
        img = np.arange(2 * 2 * 3, dtype=np.uint8).reshape(2, 2, 3)
        num_flipped = sum(
            not np.array_equal(tr(image=img)["image"], img) for _ in range(2000)
        )
        assert num_flipped / 2000 == pytest.approx(0.5, abs=0.06)
