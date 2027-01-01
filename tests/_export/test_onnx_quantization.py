#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from numpy.typing import NDArray
from torch import Tensor
from torch.nn import Conv2d, Linear, Module

from lightly_train._export import onnx_quantization
from lightly_train._export.onnx_helpers import TORCH_ONNX_DYNAMO_AVAILABLE
from lightly_train.types import PathLike

pytestmark = pytest.mark.requires("onnx", "onnxruntime", TORCH_ONNX_DYNAMO_AVAILABLE)


class _Model(Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = Conv2d(3, 8, kernel_size=2, stride=2)
        self.query = Linear(8, 8)
        self.head = Linear(8, 4)

    def forward(self, images: Tensor) -> Tensor:
        x = self.conv(images).flatten(2).transpose(1, 2)
        attention = (self.query(x) @ x.transpose(1, 2)).softmax(dim=-1)
        out: Tensor = self.head(attention @ x)
        return out


def _get_inputs(image: PathLike) -> dict[str, NDArray[Any]]:
    images = np.random.default_rng(int(str(image))).random((1, 3, 8, 8))
    # The first channel has much larger values than the others.
    images[:, 0] *= 100
    return {"images": images.astype(np.float32)}


def _export(path: Path) -> dict[str, list[str]]:
    import onnx

    torch.manual_seed(0)
    program = torch.export.export(_Model().eval(), (torch.rand(1, 3, 8, 8),))
    torch.onnx.export(program, f=str(path), input_names=["images"], dynamo=True)
    return onnx_quantization.get_node_modules(model=onnx.load(path), program=program)


def _run(path: Path) -> NDArray[Any]:
    import onnxruntime as ort

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    output: NDArray[Any] = session.run(None, _get_inputs("100"))[0]
    return output


def _get_quantized_modules(path: Path, node_modules: dict[str, list[str]]) -> set[str]:
    """Return the modules with a quantized activation input."""
    import onnx

    graph = onnx.load(path).graph
    dequantized = {
        output
        for node in graph.node
        if node.op_type == "DequantizeLinear"
        for output in node.output
    }
    return {
        module
        for node in graph.node
        if node.op_type in ("Conv", "MatMul", "Gemm") and node.input[0] in dequantized
        for module in node_modules[node.name]
        if module in ("conv", "query", "head")
    }


def test_get_node_modules(tmp_path: Path) -> None:
    node_modules = _export(tmp_path / "model.onnx")

    modules = {module for names in node_modules.values() for module in names}
    assert {"conv", "query", "head"} <= modules


@pytest.mark.parametrize("smooth_quant", [False, True])
def test_quantize_onnx(tmp_path: Path, smooth_quant: bool) -> None:
    import onnx

    path = tmp_path / "model.onnx"
    node_modules = _export(path)
    expected = _run(path)

    onnx_quantization.quantize_onnx(
        path=path,
        images=[str(i) for i in range(4)],
        get_inputs=_get_inputs,
        node_modules=node_modules,
        float_modules=(),
        smooth_quant=smooth_quant,
    )

    model = onnx.load(path)
    onnx.checker.check_model(model, full_check=True)
    assert _get_quantized_modules(path, node_modules) == {"conv", "query", "head"}
    # TensorRT only supports symmetric int8.
    initializers = {
        initializer.name: onnx.numpy_helper.to_array(initializer)
        for initializer in model.graph.initializer
    }
    zero_points = [
        initializers[node.input[2]]
        for node in model.graph.node
        if node.op_type in ("QuantizeLinear", "DequantizeLinear")
    ]
    assert all(zero_point.dtype == np.int8 for zero_point in zero_points)
    assert all((zero_point == 0).all() for zero_point in zero_points)
    np.testing.assert_allclose(_run(path), expected, atol=0.1 * np.abs(expected).max())


@pytest.mark.parametrize("float_module", ["head", "he*"])
def test_quantize_onnx__float_modules(tmp_path: Path, float_module: str) -> None:
    path = tmp_path / "model.onnx"
    node_modules = _export(path)

    onnx_quantization.quantize_onnx(
        path=path,
        images=["0"],
        get_inputs=_get_inputs,
        node_modules=node_modules,
        float_modules=(float_module,),
        smooth_quant=False,
    )

    assert _get_quantized_modules(path, node_modules) == {"conv", "query"}


def test_quantize_onnx__unknown_float_module(tmp_path: Path) -> None:
    path = tmp_path / "model.onnx"
    node_modules = _export(path)

    with pytest.raises(ValueError, match="No ONNX nodes found for module 'hea'"):
        onnx_quantization.quantize_onnx(
            path=path,
            images=["0"],
            get_inputs=_get_inputs,
            node_modules=node_modules,
            float_modules=("hea",),
            smooth_quant=False,
        )


def test__smooth_onnx(tmp_path: Path) -> None:
    import onnx

    path = tmp_path / "model.onnx"
    _export(path)
    expected = _run(path)

    onnx_quantization._smooth_onnx(path=path, images=["0", "1"], get_inputs=_get_inputs)

    assert any(node.name.startswith("smooth_") for node in onnx.load(path).graph.node)
    np.testing.assert_allclose(_run(path), expected, rtol=1e-3, atol=1e-3)
