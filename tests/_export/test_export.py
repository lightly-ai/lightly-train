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
from pytest_mock import MockerFixture
from torch import Tensor

from lightly_train._export import export


def test__verify_low_precision_outputs(mocker: MockerFixture) -> None:
    warning = mocker.spy(export.logger, "warning")
    expected = [torch.rand(2, 10, 3)]
    # Small differences and a different query order are accepted.
    export._verify_low_precision_outputs(
        output_names=["boxes"], expected=expected, outputs=[expected[0].flip(1) + 0.01]
    )
    warning.assert_not_called()
    export._verify_low_precision_outputs(
        output_names=["boxes"], expected=expected, outputs=[expected[0] * 3]
    )
    warning.assert_called_once()
    assert "'boxes'" in warning.call_args.args[0]


@pytest.mark.parametrize(
    "output, match",
    [
        (torch.rand(2, 4), "Shape of exported output 'scores'"),
        (torch.full((2, 3), float("nan")), "'scores' is not finite"),
    ],
)
def test__verify_low_precision_outputs__invalid(output: Tensor, match: str) -> None:
    with pytest.raises(AssertionError, match=match):
        export._verify_low_precision_outputs(
            output_names=["scores"], expected=[torch.rand(2, 3)], outputs=[output]
        )


def test__relative_error__logits_use_scores() -> None:
    # Different background logits hardly change the scores.
    error = export._relative_error(
        name="logits",
        expected=torch.tensor([[[4.0], [-9.0]]]),
        output=torch.tensor([[[4.0], [-12.0]]]),
    )
    assert error < 0.01
