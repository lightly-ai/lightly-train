#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

import pytest
import torch
from torch.nn import Linear, Module, Sequential

from lightly_train._task_models.object_detection_components import hooks
from lightly_train._task_models.object_detection_components.dfine_decoder import (
    DFINETransformer,
)
from lightly_train._task_models.object_detection_components.rtdetrv2_decoder import (
    RTDETRTransformerv2,
)


@pytest.mark.parametrize("decoder_class", [DFINETransformer, RTDETRTransformerv2])
@pytest.mark.parametrize("checkpoint_classes", [2, 3, 5])
@pytest.mark.parametrize("num_denoising", [0, 4])
def test_score_head_reuse_or_reinit_hook__load_decoder(
    decoder_class: type[DFINETransformer] | type[RTDETRTransformerv2],
    checkpoint_classes: int,
    num_denoising: int,
) -> None:
    def create_decoder(num_classes: int) -> Module:
        return decoder_class(
            num_classes=num_classes,
            hidden_dim=32,
            num_queries=4,
            feat_channels=[32],
            feat_strides=[8],
            num_levels=1,
            nhead=4,
            num_layers=2,
            dim_feedforward=64,
            num_denoising=num_denoising,
        )

    # Nest the decoders to exercise the state-dict prefix used by task models.
    source = Sequential(create_decoder(num_classes=checkpoint_classes))
    target = Sequential(create_decoder(num_classes=3))
    checkpoint = source.state_dict()
    for value in checkpoint.values():
        if value.is_floating_point():
            value.fill_(0.75)
    initial = {key: value.clone() for key, value in target.state_dict().items()}
    target.load_state_dict(checkpoint, strict=True)

    for key, actual in target.state_dict().items():
        if "score_head" in key and checkpoint_classes != 3:
            torch.testing.assert_close(actual, initial[key])
        elif "denoising_class_embed" in key and checkpoint_classes != 3:
            torch.testing.assert_close(actual[:-1], initial[key][:-1])
            # The last embedding is padding, not a dataset-specific class.
            torch.testing.assert_close(actual[-1], checkpoint[key][-1])
        else:
            torch.testing.assert_close(actual, checkpoint[key])


@pytest.mark.parametrize("checkpoint_classes", [2, 3, 5])
@pytest.mark.parametrize("bias", [False, True])
def test__reuse_or_reinit(checkpoint_classes: int, bias: bool) -> None:
    head = Linear(in_features=4, out_features=3, bias=bias, dtype=torch.float64)
    checkpoint = {"weight": torch.full((checkpoint_classes, 4), 0.75)}
    if bias:
        checkpoint["bias"] = torch.full((checkpoint_classes,), 0.75)
    initial = {key: value.clone() for key, value in head.state_dict().items()}
    adjusted = hooks._reuse_or_reinit(
        head_module=head,
        state_dict=checkpoint,
        weight_key="weight",
        bias_key="bias",
    )
    assert adjusted == (checkpoint_classes != 3)
    if adjusted:
        for key, value in checkpoint.items():
            torch.testing.assert_close(value, initial[key])
            assert not value.requires_grad
            assert value.data_ptr() != head.state_dict()[key].data_ptr()
    else:
        for value in checkpoint.values():
            assert torch.all(value == 0.75)


def test__reuse_or_reinit__missing_weight() -> None:
    head = Linear(in_features=4, out_features=3)
    checkpoint = {"unrelated": torch.ones(1)}
    assert not hooks._reuse_or_reinit(
        head_module=head,
        state_dict=checkpoint,
        weight_key="weight",
        bias_key="bias",
    )
    assert list(checkpoint) == ["unrelated"]


def _rows(num_rows: int, offset: float = 0.0) -> torch.Tensor:
    # Row i is filled with offset + i, so each row identifies its class.
    return (torch.arange(num_rows, dtype=torch.float32) + offset)[:, None].repeat(1, 4)


@pytest.mark.parametrize(
    "checkpoint_classes, classes, expected",
    [
        # Same count, unrelated classes: nothing is reused.
        (["car", "bus", "truck"], ["polyp", "ulcer", "bleeding"], [-1, -1, -1]),
        # Same count, reordered classes: rows follow the names.
        (["car", "bus", "truck"], ["truck", "car", "bus"], [2, 0, 1]),
        # Same count, partial overlap.
        (["car", "bus", "truck"], ["truck", "polyp", "car"], [2, -1, 0]),
        # Different count: the shared classes are still reused.
        (["person", "bicycle", "car", "bus", "truck"], ["car", "person"], [2, 0]),
        (["car", "bus"], ["bus", "polyp", "car"], [1, -1, 0]),
    ],
)
def test_remap_class_rows_by_name(
    checkpoint_classes: list[str], classes: list[str], expected: list[int]
) -> None:
    keys = [
        "model.decoder.enc_score_head.weight",
        "model.decoder.enc_score_head.bias",
        "ema_model.model.decoder.dec_score_head.0.weight",
        "ema_model.model.decoder.dec_score_head.1.bias",
    ]
    state_dict = {}
    target_state_dict = {}
    for key in keys:
        checkpoint_rows = _rows(len(checkpoint_classes))
        target_rows = _rows(len(classes), offset=100.0)
        if key.endswith("bias"):
            checkpoint_rows, target_rows = checkpoint_rows[:, 0], target_rows[:, 0]
        state_dict[key] = checkpoint_rows
        target_state_dict[key] = target_rows
    state_dict["model.backbone.weight"] = torch.ones(3)

    hooks.remap_class_rows_by_name(
        state_dict,
        target_state_dict=target_state_dict,
        checkpoint_classes=checkpoint_classes,
        classes=classes,
    )

    for key in keys:
        actual = state_dict[key]
        assert actual.shape[0] == len(classes)
        for row, checkpoint_row in enumerate(expected):
            if checkpoint_row >= 0:
                assert torch.all(actual[row] == checkpoint_row)
            else:
                torch.testing.assert_close(actual[row], target_state_dict[key][row])
    torch.testing.assert_close(state_dict["model.backbone.weight"], torch.ones(3))


def test_remap_class_rows_by_name__denoising_keeps_checkpoint_padding() -> None:
    key = "decoder.denoising_class_embed.weight"
    # 3 classes plus one padding row.
    state_dict = {key: _rows(4)}
    target_state_dict = {key: _rows(4, offset=100.0)}
    hooks.remap_class_rows_by_name(
        state_dict,
        target_state_dict=target_state_dict,
        checkpoint_classes=["car", "bus", "truck"],
        classes=["truck", "polyp", "car"],
    )
    actual = state_dict[key]
    assert torch.all(actual[0] == 2)
    torch.testing.assert_close(actual[1], target_state_dict[key][1])
    assert torch.all(actual[2] == 0)
    assert torch.all(actual[3] == 3)


@pytest.mark.parametrize(
    "checkpoint_classes, classes",
    [
        (["car", "bus", "truck"], ["car", "bus", "truck"]),  # Identical.
        (["car", "car", "truck"], ["truck", "bus", "car"]),  # Duplicate in checkpoint.
        (["car", "bus", "truck"], ["truck", "truck", "car"]),  # Duplicate in model.
    ],
)
def test_remap_class_rows_by_name__unchanged(
    checkpoint_classes: list[str], classes: list[str]
) -> None:
    key = "decoder.dec_score_head.0.weight"
    state_dict = {key: _rows(3)}
    hooks.remap_class_rows_by_name(
        state_dict,
        target_state_dict={key: _rows(3, offset=100.0)},
        checkpoint_classes=checkpoint_classes,
        classes=classes,
    )
    torch.testing.assert_close(state_dict[key], _rows(3))


def test_remap_class_rows_by_name__skips_class_agnostic_head() -> None:
    # A class-agnostic encoder score head has a single output row.
    key = "decoder.enc_score_head.weight"
    state_dict = {key: _rows(1)}
    hooks.remap_class_rows_by_name(
        state_dict,
        target_state_dict={key: _rows(1, offset=100.0)},
        checkpoint_classes=["car", "bus", "truck"],
        classes=["truck", "polyp", "car"],
    )
    torch.testing.assert_close(state_dict[key], _rows(1))


@pytest.mark.parametrize("decoder_class", [DFINETransformer, RTDETRTransformerv2])
@pytest.mark.parametrize("num_denoising", [0, 4])
def test_remap_class_rows_by_name__load_decoder(
    decoder_class: type[DFINETransformer] | type[RTDETRTransformerv2],
    num_denoising: int,
) -> None:
    def create_decoder() -> Module:
        return decoder_class(
            num_classes=3,
            hidden_dim=32,
            num_queries=4,
            feat_channels=[32],
            feat_strides=[8],
            num_levels=1,
            nhead=4,
            num_layers=2,
            dim_feedforward=64,
            num_denoising=num_denoising,
        )

    source = Sequential(create_decoder())
    target = Sequential(create_decoder())
    checkpoint = source.state_dict()
    class_row_keys = [
        key
        for key in checkpoint
        if "score_head" in key or "denoising_class_embed" in key
    ]
    assert class_row_keys
    for key in class_row_keys:
        # Fill row i with i so that each row identifies its checkpoint class.
        rows = torch.arange(checkpoint[key].shape[0], dtype=checkpoint[key].dtype)
        checkpoint[key].copy_(rows.view(-1, *[1] * (checkpoint[key].ndim - 1)))
    initial = {key: value.clone() for key, value in target.state_dict().items()}

    hooks.remap_class_rows_by_name(
        checkpoint,
        target_state_dict=target.state_dict(),
        checkpoint_classes=["car", "bus", "truck"],
        classes=["truck", "polyp", "car"],
    )
    target.load_state_dict(checkpoint, strict=True)

    actual = target.state_dict()
    for key in class_row_keys:
        assert torch.all(actual[key][0] == 2)  # truck
        torch.testing.assert_close(actual[key][1], initial[key][1])  # polyp is new
        assert torch.all(actual[key][2] == 0)  # car
        if "denoising_class_embed" in key:
            assert torch.all(actual[key][3] == 3)  # padding row


def test_remap_class_rows_by_name__key_prefixes() -> None:
    # A train checkpoint holds model and EMA weights. Both are matched against the
    # task model's keys, so the rows are remapped whichever of the two is loaded.
    task_key = "decoder.dec_score_head.0.weight"
    state_dict = {
        f"model.{task_key}": _rows(3),
        f"ema_model.model.{task_key}": _rows(3, offset=10.0),
    }
    target_state_dict = {task_key: _rows(3, offset=100.0)}
    hooks.remap_class_rows_by_name(
        state_dict,
        target_state_dict=target_state_dict,
        checkpoint_classes=["car", "bus", "truck"],
        classes=["truck", "polyp", "car"],
        key_prefixes=("ema_model.model.", "model."),
    )
    for prefix, offset in [("model.", 0.0), ("ema_model.model.", 10.0)]:
        actual = state_dict[f"{prefix}{task_key}"]
        assert torch.all(actual[0] == offset + 2)  # truck
        torch.testing.assert_close(actual[1], target_state_dict[task_key][1])
        assert torch.all(actual[2] == offset + 0)  # car
