#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

import random

import numpy as np
from albumentations import BaseCompose
from lightning_utilities.core.imports import RequirementCache
from torch.utils.data import get_worker_info

from lightly_train import _distributed

# Normalize supports the `normalization` argument.
ALBUMENTATIONS_GEQ_1_4_4 = RequirementCache("albumentations>=1.4.4")
# BboxParams supports the `clip` argument.
ALBUMENTATIONS_GEQ_1_4_5 = RequirementCache("albumentations>=1.4.5")
# `crop_bbox_by_coords` no longer takes crop height and width.
ALBUMENTATIONS_GEQ_1_4_11 = RequirementCache("albumentations>=1.4.11")
# Bboxes are numpy arrays instead of lists of tuples.
ALBUMENTATIONS_GEQ_1_4_15 = RequirementCache("albumentations>=1.4.15")
# Transforms use `get_params_dependent_on_data` and seeded `py_random` and
# `random_generator`.
ALBUMENTATIONS_GEQ_1_4_21 = RequirementCache("albumentations>=1.4.21")
# Solarize uses `threshold_range` instead of `threshold`.
ALBUMENTATIONS_GEQ_1_4_22 = RequirementCache("albumentations>=1.4.22")
# Albumentations 2 API: `size` instead of `height` and `width`, `fill` instead of
# `value`. Also needed for `record_geometry` in view transforms.
ALBUMENTATIONS_GEQ_2_0_0 = RequirementCache("albumentations>=2.0.0")
# BboxParams supports the `filter_invalid_bboxes` argument.
ALBUMENTATIONS_GEQ_2_0_1 = RequirementCache("albumentations>=2.0.1")


def seed_in_worker(transform: BaseCompose) -> None:
    """Reseed the transform on its first use in a dataloader worker.

    Albumentations transforms own their random generators. Workers receive a copy of
    them and would all draw the same parameters. No-op in the main process.
    """
    if getattr(transform, "_is_seeded_in_worker", False):
        return
    worker_info = get_worker_info()
    if worker_info is None or not ALBUMENTATIONS_GEQ_1_4_21:
        return
    seed_sequence = np.random.SeedSequence(
        [
            # Differs between workers and dataloader iterators.
            worker_info.seed,
            # The worker seed can be the same on all ranks.
            _distributed.get_node_rank() or 0,
            _distributed.get_global_rank() or 0,
            # Differs between transforms in the same worker.
            int(np.random.randint(2**31 - 1)),
        ]
    )
    # Don't use set_random_seed, it gives all child transforms the same seed and
    # correlates their parameters.
    transform.set_random_state(
        np.random.default_rng(seed_sequence),
        random.Random(int(seed_sequence.generate_state(1, np.uint64)[0])),
    )
    transform._is_seeded_in_worker = True
