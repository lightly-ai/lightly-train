#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pytest
import torch
from torch import Tensor, nn

from lightly_train._commands import benchmark_backends
from lightly_train._commands.benchmark_backends import TorchBackend
from lightly_train._commands.benchmark_types import TorchBackendArgs
from lightly_train._task_models.task_model import TaskModel


class _FakeModel(TaskModel):
    def __init__(self) -> None:
        super().__init__(
            init_args={"self": self, "__class__": type(self)},
        )
        self.norm = nn.BatchNorm1d(1)

    def forward_backend(self, x: Tensor) -> Any:
        return (x, x)

    def postprocess(
        self,
        raw_outputs: Any,
        metadata: Sequence[object],
        **kwargs: Any,
    ) -> list[dict[str, Tensor]]:
        return [{} for _ in metadata]


class TestTorchBackend:
    def test_init__sets_eval_mode(self) -> None:
        model = _FakeModel().train()

        TorchBackend(
            model=model, backend_args=TorchBackendArgs(), device=torch.device("cpu")
        )

        assert not model.training
        assert not model.norm.training

    def test_run_batch__syncs_around_forward(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[str] = []
        model = _FakeModel()
        backend = TorchBackend(
            model=model, backend_args=TorchBackendArgs(), device=torch.device("cpu")
        )
        monkeypatch.setattr(
            benchmark_backends, "_synchronize", lambda device: calls.append("sync")
        )

        def forward_backend(x: Tensor) -> tuple[Tensor, Tensor]:
            calls.append("forward")
            return (x, x)

        monkeypatch.setattr(model, "forward_backend", forward_backend)

        backend.run_batch(
            {"image": torch.zeros(2, 3, 8, 8), "original_size": [(8, 8), (8, 8)]}  # type: ignore[typeddict-item]
        )

        assert calls == ["sync", "forward", "sync"]

    def test_run_batch__fp32_skips_autocast(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        backend = TorchBackend(
            model=_FakeModel(),
            backend_args=TorchBackendArgs(precision="fp32"),
            device=torch.device("cpu"),
        )

        def autocast(*args: Any, **kwargs: Any) -> None:
            raise RuntimeError("unsupported autocast device_type")

        monkeypatch.setattr(torch, "autocast", autocast)

        backend.run_batch(
            {"image": torch.zeros(2, 3, 8, 8), "original_size": [(8, 8), (8, 8)]}  # type: ignore[typeddict-item]
        )
