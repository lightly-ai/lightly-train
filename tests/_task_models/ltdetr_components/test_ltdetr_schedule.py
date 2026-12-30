#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

import pytest

from lightly_train._task_models.ltdetr_components.ltdetr_schedule import (
    LTDETRStepSchedule,
    resolve_ltdetr_step_schedule,
)


@pytest.mark.parametrize(
    ("total_steps", "step_start", "step_flat", "step_stop"),
    [
        (100, 0, 0, 100),
        (200, 0, 100, 200),
        (300, 100, 200, 300),
        (400, 100, 200, 300),
        (1200, 400, 900, 1000),
        (7200, 400, 4000, 6000),
    ],
)
def test_resolve_ltdetr_step_schedule__resolved_windows(
    total_steps: int,
    step_start: int,
    step_flat: int,
    step_stop: int,
) -> None:
    schedule = resolve_ltdetr_step_schedule(
        total_steps=total_steps,
        num_batches_per_epoch_per_device=100,
        gradient_accumulation_steps=1,
    )
    assert schedule == LTDETRStepSchedule(
        step_start=step_start,
        step_flat=step_flat,
        step_stop=step_stop,
    )


@pytest.mark.parametrize("total_epochs", [4, 6, 9, 10, 12])
@pytest.mark.parametrize("steps_per_epoch", [7, 25, 100])
def test_resolve_ltdetr_step_schedule__non_empty_cosine_phase(
    total_epochs: int,
    steps_per_epoch: int,
) -> None:
    total_steps = total_epochs * steps_per_epoch
    schedule = resolve_ltdetr_step_schedule(
        total_steps=total_steps,
        num_batches_per_epoch_per_device=steps_per_epoch,
        gradient_accumulation_steps=1,
    )
    assert schedule.step_start <= schedule.step_flat < schedule.step_stop <= total_steps
    # The cosine phase gets one epoch.
    assert schedule.step_stop - schedule.step_flat == steps_per_epoch


@pytest.mark.parametrize(
    ("total_epochs", "step_start", "step_flat", "step_stop"),
    [
        (5, 100, 300, 400),
        (25, 400, 1600, 2100),
        (50, 400, 2900, 4200),
        (72, 400, 4000, 6000),
    ],
)
def test_resolve_ltdetr_step_schedule__unchanged_for_non_empty_cosine_phase(
    total_epochs: int,
    step_start: int,
    step_flat: int,
    step_stop: int,
) -> None:
    schedule = resolve_ltdetr_step_schedule(
        total_steps=total_epochs * 100,
        num_batches_per_epoch_per_device=100,
        gradient_accumulation_steps=1,
    )
    assert schedule == LTDETRStepSchedule(
        step_start=step_start,
        step_flat=step_flat,
        step_stop=step_stop,
    )
