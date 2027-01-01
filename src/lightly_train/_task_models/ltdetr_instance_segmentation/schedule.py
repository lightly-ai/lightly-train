#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

import math

_NO_AUG_SCALE_EPOCHS = 14
_REFERENCE_NO_AUG_EPOCHS = 2


def resolve_no_aug_steps(
    *,
    total_steps: int,
    num_batches_per_epoch_per_device: int,
    gradient_accumulation_steps: int,
) -> int:
    """Resolve the no-augmentation tail for the ECSeg schedule."""
    num_steps_per_epoch = num_batches_per_epoch_per_device / gradient_accumulation_steps
    total_epochs = total_steps / num_steps_per_epoch
    no_aug_epochs = min(
        _REFERENCE_NO_AUG_EPOCHS,
        round(total_epochs * _REFERENCE_NO_AUG_EPOCHS / _NO_AUG_SCALE_EPOCHS),
    )
    return math.floor(no_aug_epochs * num_steps_per_epoch)
