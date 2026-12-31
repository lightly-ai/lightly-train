#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

from typing import Any, List

import numpy as np
import pytest
from albumentations import Compose, HorizontalFlip, RandomBrightnessContrast
from pytest import MonkeyPatch
from torch.utils.data import DataLoader, Dataset

from lightly_train._transforms import albumentations_helpers
from lightly_train._transforms.albumentations_helpers import ALBUMENTATIONS_GEQ_1_4_21

from .. import helpers

pytestmark = pytest.mark.requires(ALBUMENTATIONS_GEQ_1_4_21)


class _Transform:
    def __init__(self) -> None:
        self.transform = Compose(
            [HorizontalFlip(p=0.5), RandomBrightnessContrast(p=0.5)]
        )

    def __call__(self, input: Any) -> list[float]:
        albumentations_helpers.seed_in_worker(self.transform)
        # Draw from the generators of the child transforms.
        return [t.py_random.random() for t in self.transform.transforms]


class _Dataset(Dataset[List[float]]):
    def __init__(self) -> None:
        self.transform = _Transform()

    def __len__(self) -> int:
        return 4

    def __getitem__(self, index: int) -> list[float]:
        return self.transform(None)


def _worker_init_fn(worker_id: int) -> None:
    # Same seed in all workers.
    np.random.seed(0)


def test_seed_in_worker() -> None:
    outputs = helpers.transform_in_workers(_Transform(), input=None)
    helpers.assert_all_different(outputs)
    # Child transforms must not draw the same values.
    helpers.assert_all_different([value for out in outputs[0] for value in out])
    # Same seed, same values.
    assert helpers.transform_in_workers(_Transform(), input=None) == outputs


def test_seed_in_worker__dataloader() -> None:
    dataloader = DataLoader(
        _Dataset(), batch_size=None, num_workers=2, worker_init_fn=_worker_init_fn
    )
    # Workers and iterators must not draw the same values.
    outputs = [value for _ in range(2) for out in dataloader for value in out]
    helpers.assert_all_different(outputs)


def test_seed_in_worker__ranks(monkeypatch: MonkeyPatch) -> None:
    outputs = []
    for node_rank, rank in [("0", "0"), ("0", "1"), ("1", "0")]:
        monkeypatch.setenv("NODE_RANK", node_rank)
        monkeypatch.setenv("RANK", rank)
        outputs += helpers.transform_in_workers(
            _Transform(), input=None, worker_seeds=[0]
        )
    helpers.assert_all_different(outputs)


def test_seed_in_worker__main_process() -> None:
    transform = Compose([HorizontalFlip(p=0.5)])
    random_generator = transform.random_generator
    albumentations_helpers.seed_in_worker(transform)
    assert transform.random_generator is random_generator
