#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest
import torch

from lightly_train._export import tensorrt_helpers


def test_export_tensorrt__rejects_tensorrt_11(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_tensorrt = types.ModuleType("tensorrt")
    fake_tensorrt.__version__ = "11.0.0"  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "tensorrt", fake_tensorrt)
    monkeypatch.setattr(tensorrt_helpers, "TENSORRT_GEQ_11", (True,))

    def export_onnx_fn(**kwargs: object) -> None:
        raise AssertionError("ONNX export must not run.")

    with pytest.raises(RuntimeError, match=r"TensorRT>=11 is not supported yet"):
        tensorrt_helpers.export_tensorrt(
            export_onnx_fn=export_onnx_fn,
            out=tmp_path / "model.engine",
            precision="fp32",
            model_dtype=torch.float32,
        )
