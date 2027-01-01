#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

import contextlib
import os
from collections.abc import Iterable
from typing import Any, Callable, Dict, Generator, cast

import torch
from torch import Tensor
from torch.nn import Module

from lightly_train.types import PathLike


# TODO(Guarin, 12/25): When you remove this context manager, also remove
# the corresponding weights_only warning in _warnings.py
@contextlib.contextmanager
def _torch_weights_only_false() -> Generator[None, None, None]:
    """All torch.load calls within this context will run with weights_only=False."""
    previous_state = os.environ.get("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD")
    try:
        os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
        yield
    finally:
        if previous_state is not None:
            os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = previous_state
        else:
            del os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"]


def load_checkpoint_metadata(path: PathLike) -> dict[str, Any]:
    """Load a checkpoint without tensor data if supported, otherwise on the CPU."""
    try:
        ckpt = torch.load(path, map_location="meta", weights_only=False)
    except (TypeError, RuntimeError, NotImplementedError, AttributeError):
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
    return cast(Dict[str, Any], ckpt)


def autocast_disabled(device_type: str) -> contextlib.AbstractContextManager[None]:
    """Returns a context that disables autocast for the device type."""
    # torch<2.5 raises for devices without autocast support (e.g. MPS) even if
    # autocast is disabled. Autocast cannot be active on such devices.
    try:
        return torch.autocast(device_type=device_type, enabled=False)
    except RuntimeError:
        return contextlib.nullcontext()


def is_cpu_autocast_enabled() -> bool:
    """Returns whether autocast is enabled for the CPU."""
    # torch<2.4 does not accept a device type and newer versions deprecate
    # is_autocast_cpu_enabled.
    try:
        return torch.is_autocast_enabled("cpu")
    except TypeError:
        return torch.is_autocast_cpu_enabled()


def call_in_fp32(module: Module, *args: Any) -> Any:
    """Calls the module with its floating point weights cast to fp32."""
    # Only cast if needed, so that fp32 models are traced and compiled as usual.
    fp32_tensors = {
        name: tensor.float()
        for name, tensor in (*module.named_parameters(), *module.named_buffers())
        if tensor.is_floating_point() and tensor.dtype != torch.float32
    }
    if not fp32_tensors:
        return module(*args)
    return torch.func.functional_call(module, fp32_tensors, args)


def register_load_state_dict_pre_hook(
    module: Module,
    hook: Callable[[Module, dict[str, Any], str, Any, Any], None],
) -> None:
    """Registers a load_state_dict pre-hook on the module.

    Handles backwards compatibility for PyTorch <= 2.4.

    Args:
        module: The module to register the hook on.
        hook:
            The hook function to register. Should have the signature:
            hook(module: Module, state_dict: dict[str, Any], prefix: str, *args: Any, **kwargs: Any) -> None
    """
    if hasattr(module, "register_load_state_dict_pre_hook"):
        module.register_load_state_dict_pre_hook(hook)  # type: ignore[no-untyped-call]
    else:
        # Backwards compatibility for PyTorch <= 2.4
        module._register_load_state_dict_pre_hook(hook, with_module=True)  # type: ignore[no-untyped-call]


def set_warn_on_accumulate_grad_stream_mismatch(value: bool) -> None:
    # Avoids the following warning when using DDP:
    #
    # UserWarning: The AccumulateGrad node's stream does not match the stream of the
    # node that produced the incoming gradient. This may incur unnecessary
    # synchronization and break CUDA graph capture if the AccumulateGrad node's stream
    # is the default stream. This mismatch is caused by an AccumulateGrad node created
    # prior to the current iteration being kept alive. This can happen if the autograd
    # graph is still being kept alive by tensors such as the loss, or if you are using
    # DDP, which will stash a reference to the node. To resolve the mismatch, delete all
    # references to the autograd graph or ensure that DDP initialization is performed
    # under the same stream as subsequent forwards. If the mismatch is intentional, you
    # can use torch.autograd.graph.set_warn_on_accumulate_grad_stream_mismatch(False) to
    # suppress this warning.
    if hasattr(torch.autograd.graph, "set_warn_on_accumulate_grad_stream_mismatch"):
        torch.autograd.graph.set_warn_on_accumulate_grad_stream_mismatch(value)  # type: ignore


@torch.no_grad()
def update_ema_tensors(
    tensors: list[Tensor],
    tensors_ema: list[Tensor],
    m: float,
) -> None:
    """Updates tensors with an exponential moving average using foreach ops."""
    if not tensors_ema:
        return

    torch._foreach_mul_(tensors_ema, m)
    torch._foreach_add_(tensors_ema, tensors, alpha=1.0 - m)


@torch.no_grad()
def update_momentum(model: Module, model_ema: Module, m: float) -> None:
    """Updates parameters of `model_ema` with the EMA of `model`."""
    update_ema_tensors(
        tensors=list(model.parameters()),
        tensors_ema=list(model_ema.parameters()),
        m=m,
    )


@torch.no_grad()
def total_gradient_norm(parameters: Iterable[Tensor]) -> Tensor:
    """Total L2 gradient norm across all parameters that currently have a gradient.

    Computed without clipping or otherwise mutating the gradients. The accumulator
    is initialized lazily from the first parameter with a grad, so it lives on the
    same device as the gradients (works on CPU, CUDA, MPS, meta).

    Returns a zero scalar (on CPU) when no parameter has a gradient.
    """
    total_sq: Tensor | None = None
    for p in parameters:
        if p.grad is not None:
            sq = p.grad.detach().pow(2).sum()
            total_sq = sq if total_sq is None else total_sq + sq
    if total_sq is None:
        return torch.tensor(0.0)
    return total_sq.sqrt()
