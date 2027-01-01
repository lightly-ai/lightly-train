#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

import ast
import fnmatch
import math
import re
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Callable

import numpy as np
from numpy.typing import NDArray
from torch.export import ExportedProgram

from lightly_train._export.onnx_helpers import fix_topological_order
from lightly_train.types import PathLike

if TYPE_CHECKING:
    import onnx

_QUANTIZED_OP_TYPES = ("Conv", "MatMul", "Gemm")
_MAX_SMOOTHING_IMAGES = 50


def get_node_modules(
    *, model: onnx.ModelProto, program: ExportedProgram
) -> dict[str, list[str]]:
    """Return the names of the modules that each ONNX node belongs to.

    Only works before the model is simplified with onnxslim, which drops the metadata.
    """
    parameters = program.graph_signature.inputs_to_parameters
    node_modules = {}
    for node in model.graph.node:
        metadata = {prop.key: prop.value for prop in node.metadata_props}
        # The scopes are empty for some modules, e.g. the box heads of LT-DETR. Get their
        # names from the parameters that the node uses. Node names are not reliable
        # because the ONNX export renumbers them.
        node_modules[node.name] = [
            *ast.literal_eval(metadata.get("pkg.torch.onnx.name_scopes", "[]")),
            *(
                parameters[name].rpartition(".")[0]
                for name in re.findall(
                    r"%(\w+)", metadata.get("pkg.torch.onnx.fx_node", "")
                )
                if name in parameters
            ),
        ]
    return node_modules


def quantize_onnx(
    *,
    path: PathLike,
    images: Sequence[PathLike],
    get_inputs: Callable[[PathLike], dict[str, NDArray[Any]]],
    node_modules: Mapping[str, Sequence[str]],
    float_modules: Sequence[str],
    smooth_quant: bool,
) -> None:
    """Insert int8 QuantizeLinear and DequantizeLinear nodes for TensorRT in place.

    Args:
        path:
            Path to the fp32 ONNX model.
        images:
            Calibration images.
        get_inputs:
            Returns the model inputs for an image.
        node_modules:
            Module names of each node, see ``get_node_modules``.
        float_modules:
            Names of modules that stay in floating point. Supports "*".
        smooth_quant:
            If True, apply SmoothQuant before the quantization.
    """
    import onnx
    from onnxruntime.quantization import (
        CalibrationDataReader,
        CalibrationMethod,
        QuantFormat,
        QuantType,
        quantize_static,
    )

    class Reader(CalibrationDataReader):  # type: ignore[misc]
        def __init__(self) -> None:
            self._inputs = map(get_inputs, images)

        def get_next(self) -> dict[str, NDArray[Any]] | None:
            return next(self._inputs, None)

    if smooth_quant:
        step = math.ceil(len(images) / _MAX_SMOOTHING_IMAGES)
        _smooth_onnx(path=path, images=images[::step], get_inputs=get_inputs)

    model = onnx.load(str(path))
    quantize_static(
        model_input=model,
        model_output=str(path),
        calibration_data_reader=Reader(),
        quant_format=QuantFormat.QDQ,
        op_types_to_quantize=list(_QUANTIZED_OP_TYPES),
        nodes_to_exclude=[
            *_get_dynamic_matmul_names(model),
            *_get_float_node_names(
                model=model, node_modules=node_modules, float_modules=float_modules
            ),
        ],
        per_channel=True,
        # TensorRT only supports symmetric int8.
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        calibrate_method=CalibrationMethod.MinMax,
        extra_options={
            "ActivationSymmetric": True,
            "WeightSymmetric": True,
            # Average the ranges over the images to be less sensitive to outliers.
            "CalibMovingAverage": True,
            # TensorRT does not support int32 bias.
            "QuantizeBias": False,
            "OpTypesToExcludeOutputQuantization": list(_QUANTIZED_OP_TYPES),
        },
    )


def _smooth_onnx(
    *,
    path: PathLike,
    images: Sequence[PathLike],
    get_inputs: Callable[[PathLike], dict[str, NDArray[Any]]],
) -> None:
    """Move large activation channels into the weights of linear layers in place.

    Implements SmoothQuant (https://arxiv.org/abs/2211.10438). The outputs of the model
    do not change.
    """
    import onnx
    import onnxruntime as ort
    from onnx import helper, numpy_helper

    model = onnx.load(str(path))
    graph = model.graph
    weights = {initializer.name: initializer for initializer in graph.initializer}
    # Layers with the same input share one scale.
    layers: dict[str, list[onnx.NodeProto]] = {}
    for node in graph.node:
        if (
            node.op_type == "MatMul"
            and node.input[0] not in weights
            and node.input[1] in weights
            and len(weights[node.input[1]].dims) == 2
        ):
            layers.setdefault(node.input[0], []).append(node)

    names = list(layers)
    observed = onnx.ModelProto()
    observed.CopyFrom(model)
    observed.graph.output.extend(helper.make_empty_tensor_value_info(n) for n in names)
    session = ort.InferenceSession(
        observed.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    activation_max = {name: np.float32(0) for name in names}
    for image in images:
        for name, value in zip(names, session.run(names, get_inputs(image))):
            channel_max = np.abs(value).reshape(-1, value.shape[-1]).max(axis=0)
            activation_max[name] = activation_max[name] + channel_max

    scale_nodes = {}
    for i, (name, nodes) in enumerate(layers.items()):
        arrays = [numpy_helper.to_array(weights[node.input[1]]) for node in nodes]
        weight_max = np.max([np.abs(array).max(axis=1) for array in arrays], axis=0)
        x_max = np.maximum(activation_max[name] / len(images), 1e-5)
        scale = np.sqrt(x_max / np.maximum(weight_max, 1e-5))
        scale = scale / np.exp(np.log(scale).mean())
        scale = np.clip(scale, 1e-3, 1e3).astype(np.float32)
        graph.initializer.append(
            numpy_helper.from_array(1 / scale, f"smooth_scale_{i}")
        )
        scale_nodes[name] = helper.make_node(
            "Mul",
            [name, f"smooth_scale_{i}"],
            [f"smooth_output_{i}"],
            name=f"smooth_mul_{i}",
        )
        for j, (node, array) in enumerate(zip(nodes, arrays)):
            weight_name = f"smooth_weight_{i}_{j}"
            graph.initializer.append(
                numpy_helper.from_array(
                    (array * scale[:, None]).astype(np.float32), weight_name
                )
            )
            node.input[0] = f"smooth_output_{i}"
            node.input[1] = weight_name

    graph.node.extend(scale_nodes.values())
    used = {name for node in graph.node for name in node.input}
    unused = [weight for weight in graph.initializer if weight.name not in used]
    for weight in unused:
        graph.initializer.remove(weight)
    fix_topological_order(model)
    onnx.save(model, str(path))


def _get_dynamic_matmul_names(model: onnx.ModelProto) -> list[str]:
    """Return MatMuls without weights, e.g. the attention products."""
    weights = {initializer.name for initializer in model.graph.initializer}
    return [
        node.name
        for node in model.graph.node
        if node.op_type == "MatMul" and not weights.intersection(node.input)
    ]


def _get_float_node_names(
    *,
    model: onnx.ModelProto,
    node_modules: Mapping[str, Sequence[str]],
    float_modules: Sequence[str],
) -> list[str]:
    names = []
    for float_module in float_modules:
        module_node_names = [
            node.name
            for node in model.graph.node
            if node.op_type in _QUANTIZED_OP_TYPES
            and any(
                fnmatch.fnmatchcase(module, float_module)
                or fnmatch.fnmatchcase(module, f"{float_module}.*")
                for module in node_modules.get(node.name, [])
            )
        ]
        if not module_node_names:
            raise ValueError(f"No ONNX nodes found for module '{float_module}'.")
        names.extend(module_node_names)
    return names
