#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

from typing import Any

from pytorch_lightning import LightningModule, Trainer
from pytorch_lightning.callbacks import Callback

from lightly_train import _torch_helpers


class ResumeSeed(Callback):
    """Reseeds the global random generators when training is resumed."""

    def __init__(self, seed: int) -> None:
        super().__init__()
        self._seed = seed

    def on_load_checkpoint(
        self, trainer: Trainer, pl_module: LightningModule, checkpoint: dict[str, Any]
    ) -> None:
        _torch_helpers.seed_for_resume(seed=self._seed, step=checkpoint["global_step"])
