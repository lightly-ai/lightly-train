#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.#
"""Load-state-dict pre-hooks shared by RT-DETRv2 / D-FINE / ECSeg decoders.

These hooks adapt a pretrained checkpoint to a module configured with a
different number of classes by retaining the module's initialized
classification-related weights. Matching class counts reuse the checkpoint.

When the class names are known, ``remap_class_rows_by_name`` matches checkpoint
classes to model classes by name before loading, so that a checkpoint with the
same number of classes but different classes does not reuse unrelated rows.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import torch
from torch import Tensor
from torch.nn import Module, ModuleList

logger = logging.getLogger(__name__)

# State dict keys whose rows are indexed by class. The denoising embedding has one
# extra trailing row for padding.
_SCORE_HEAD_KEY = re.compile(
    r"(^|\.)(enc_score_head|dec_score_head\.\d+)\.(weight|bias)$"
)
_DENOISING_EMBED_KEY = re.compile(r"(^|\.)denoising_class_embed\.weight$")


def remap_class_rows_by_name(
    state_dict: dict[str, Any],
    target_state_dict: Mapping[str, Tensor],
    checkpoint_classes: Sequence[str],
    classes: Sequence[str],
    key_prefixes: Sequence[str] = (),
) -> None:
    """Match the class rows of a checkpoint to the model's classes by name.

    Rows of the score heads and denoising class embeddings are indexed by class.
    Without remapping, a checkpoint with the same number of classes is loaded row by
    row, so checkpoint class ``k`` initializes model class ``k`` even if the two
    classes are unrelated. This function rewrites those rows in place:

    - A class name present in both reuses the checkpoint row at the model's index.
    - A class name missing from the checkpoint keeps the model's initialized row.

    The rewritten tensors have the model's shape, so the shape-based
    ``*_reuse_or_reinit_hook`` hooks leave them unchanged.

    Nothing is changed if the class names are identical, if either list contains
    duplicate names, or for tensors whose first dimension does not match the number of
    classes (for example a class-agnostic encoder score head).

    Args:
        state_dict: The checkpoint state dict. Modified in place.
        target_state_dict: State dict of the model the checkpoint is loaded into.
            Provides the initialized rows.
        checkpoint_classes: Class names of the checkpoint, ordered by internal class
            index.
        classes: Class names of the model, ordered by internal class index.
        key_prefixes: Prefixes removed from a checkpoint key to find the matching
            key in ``target_state_dict``. The first matching prefix is removed. For
            example ``("ema_model.model.", "model.")`` matches both the model and the
            EMA weights of a train checkpoint against the task model's keys, so the
            rows are remapped whichever of the two is loaded.
    """
    checkpoint_classes = list(checkpoint_classes)
    classes = list(classes)
    if checkpoint_classes == classes:
        return
    if _has_duplicates(checkpoint_classes) or _has_duplicates(classes):
        logger.warning(
            "Class names of the checkpoint or the dataset are not unique. Skipping "
            "class matching by name for the classification head."
        )
        return

    checkpoint_index = {name: i for i, name in enumerate(checkpoint_classes)}
    # Pairs of (model row, checkpoint row) for classes present in both.
    matches = [
        (i, checkpoint_index[name])
        for i, name in enumerate(classes)
        if name in checkpoint_index
    ]
    any_remapped = False
    for key, checkpoint_value in state_dict.items():
        if _SCORE_HEAD_KEY.search(key):
            num_extra_rows = 0
        elif _DENOISING_EMBED_KEY.search(key):
            num_extra_rows = 1
        else:
            continue
        target_value = target_state_dict.get(_remove_prefix(key, key_prefixes))
        if (
            target_value is None
            or checkpoint_value.shape[0] != len(checkpoint_classes) + num_extra_rows
            or target_value.shape[0] != len(classes) + num_extra_rows
            or checkpoint_value.shape[1:] != target_value.shape[1:]
        ):
            continue

        remapped = target_value.detach().clone().to(checkpoint_value)
        for model_row, checkpoint_row in matches:
            remapped[model_row] = checkpoint_value[checkpoint_row]
        if num_extra_rows:
            # The trailing padding row has no class meaning.
            remapped[-num_extra_rows:] = checkpoint_value[-num_extra_rows:]
        state_dict[key] = remapped
        any_remapped = True

    if any_remapped:
        logger.info(
            "Matched classes with the checkpoint by name: reusing the classification "
            f"weights of {len(matches)} of {len(classes)} classes and re-initializing "
            f"{len(classes) - len(matches)}."
        )


def denoising_class_embed_reuse_or_reinit_hook(
    module: Module,
    state_dict: dict[str, Any],
    prefix: str,
    *args: Any,
    **kwargs: Any,
) -> None:
    """Adjust denoising class embeddings when checkpoint has different number of classes.

    If the class counts differ, retain the module's initialized class embeddings
    rather than assigning unrelated checkpoint classes to the new dataset. The
    trailing padding embedding is preserved from the checkpoint.

    Args:
        module: The module being loaded.
        state_dict: The checkpoint state dictionary.
        prefix: Prefix for parameter names in state_dict.
    """
    weight_key = f"{prefix}denoising_class_embed.weight"
    checkpoint_weight = state_dict.get(weight_key)
    if checkpoint_weight is None:
        return

    embed_module = getattr(module, "denoising_class_embed", None)
    if embed_module is None:
        return

    num_classes_checkpoint = checkpoint_weight.shape[0]
    num_classes_module = embed_module.num_embeddings
    if num_classes_checkpoint == num_classes_module:
        return

    logger.info(
        f"Checkpoint has {num_classes_checkpoint - 1} classes, module expects "
        f"{num_classes_module - 1} classes. Adjusting denoising class embeddings."
    )

    # The final row is padding and has no dataset-specific class meaning.
    state_dict[weight_key] = torch.cat(
        [
            embed_module.weight[:-1].detach().clone(),
            checkpoint_weight[-1:].to(embed_module.weight),
        ],
        dim=0,
    )


def score_head_reuse_or_reinit_hook(
    module: Module,
    state_dict: dict[str, Any],
    prefix: str,
    *args: Any,
    **kwargs: Any,
) -> None:
    _score_head_reuse_or_reinit_hook(
        module,
        state_dict,
        prefix,
        enc_or_dec="enc",
    )
    _score_head_reuse_or_reinit_hook(
        module,
        state_dict,
        prefix,
        enc_or_dec="dec",
    )


def _score_head_reuse_or_reinit_hook(
    module: Module,
    state_dict: dict[str, Any],
    prefix: str,
    enc_or_dec: Literal["enc", "dec"],
) -> None:
    """Adjust score head weights when checkpoint has different number of classes.

    Handles both single score head (e.g., encoder) and multiple score heads (e.g., decoder layers).

    Args:
        module: The module being loaded.
        state_dict: The checkpoint state dictionary.
        prefix: Prefix for parameter names in state_dict.
        enc_or_dec: Whether this is for encoder ("enc") or decoder ("dec") score head.
    """
    module_name = f"{enc_or_dec}_score_head"
    score_head = getattr(module, module_name, None)
    if score_head is None:
        return

    # Handle both single head and multiple heads (ModuleList)
    heads_to_process = (
        enumerate(score_head)
        if isinstance(score_head, ModuleList)
        else [(None, score_head)]
    )

    any_adjusted = False
    for idx, head_module in heads_to_process:
        # Construct parameter keys based on whether this is a list or single head
        if idx is not None:
            weight_key = f"{prefix}{module_name}.{idx}.weight"
            bias_key = f"{prefix}{module_name}.{idx}.bias"
        else:
            weight_key = f"{prefix}{module_name}.weight"
            bias_key = f"{prefix}{module_name}.bias"

        was_adjusted = _reuse_or_reinit(
            head_module, state_dict, weight_key=weight_key, bias_key=bias_key
        )
        any_adjusted = any_adjusted or was_adjusted

    if any_adjusted:
        logger.info(
            f"Checkpoint has different number of classes for {module_name}. "
            f"Adjusted weights/biases to match module configuration."
        )


def _reuse_or_reinit(
    head_module: Module,
    state_dict: dict[str, Any],
    *,
    weight_key: str,
    bias_key: str,
) -> bool:
    """Adjust linear head weights/biases when checkpoint has different number of classes.

    Retains the module's initialized weights and biases when the class counts
    differ, since checkpoint class indices need not match the new dataset.
    Matching class counts reuse the checkpoint unchanged.

    Args:
        head_module: The linear classification head module.
        state_dict: The checkpoint state dictionary.
        weight_key: Key to the weight parameter in state_dict.
        bias_key: Key to the bias parameter in state_dict.

    Returns:
        True if weights/biases were adjusted, False otherwise.
    """
    checkpoint_weight = state_dict.get(weight_key)
    checkpoint_bias = state_dict.get(bias_key)
    if checkpoint_weight is None:
        return False

    num_classes_checkpoint = checkpoint_weight.shape[0]
    num_classes_module = getattr(head_module, "out_features", None)
    if num_classes_module is None or num_classes_checkpoint == num_classes_module:
        return False

    state_dict[weight_key] = head_module.weight.detach().clone()
    if checkpoint_bias is not None:
        state_dict[bias_key] = head_module.bias.detach().clone()
    return True


def _remove_prefix(key: str, prefixes: Sequence[str]) -> str:
    for prefix in prefixes:
        if key.startswith(prefix):
            return key[len(prefix) :]
    return key


def _has_duplicates(names: Sequence[str]) -> bool:
    return len(set(names)) != len(names)
