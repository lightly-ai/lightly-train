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
import torch.nn.functional as F

from lightly_train._task_models.ltdetr_components.utils import (
    bilinear_grid_sample,
    deformable_attention_core_func_v2,
)


@pytest.mark.parametrize(
    ("h", "w", "hg", "wg"),
    [(80, 80, 300, 3), (40, 40, 300, 6), (20, 20, 300, 3), (13, 17, 50, 4)],
)
def test_bilinear_grid_sample__matches_grid_sample(
    h: int, w: int, hg: int, wg: int
) -> None:
    # The gather-based implementation must match F.grid_sample (bilinear, zero
    # padding, align_corners=False), including for out-of-bounds coordinates which
    # deformable attention produces.
    torch.manual_seed(0)
    im = torch.randn(4, 12, h, w)
    grid = torch.rand(4, hg, wg, 2) * 2.6 - 1.3  # spans outside [-1, 1]

    expected = F.grid_sample(
        im, grid, mode="bilinear", padding_mode="zeros", align_corners=False
    )
    got = bilinear_grid_sample(im, grid, align_corners=False)

    torch.testing.assert_close(got, expected, atol=1e-5, rtol=1e-5)


def test_deformable_attention_core__bilinear_gather_matches_default() -> None:
    # The "bilinear_gather" method (used for TensorRT-safe export) must reproduce
    # the default grid_sample-based sampling numerically.
    torch.manual_seed(0)
    bs, n_head, c = 2, 8, 16
    value_spatial_shapes = [(20, 20), (10, 10)]
    num_points_list = [4, 4]
    len_q = 30
    value_len = sum(h * w for h, w in value_spatial_shapes)

    value = torch.randn(bs, value_len, n_head, c)
    sampling_locations = torch.rand(bs, len_q, n_head, sum(num_points_list), 2)
    attention_weights = torch.rand(bs, len_q, n_head, sum(num_points_list))

    default = deformable_attention_core_func_v2(
        method="default",
        value=value,
        value_spatial_shapes=value_spatial_shapes,
        sampling_locations=sampling_locations,
        attention_weights=attention_weights,
        num_points_list=num_points_list,
    )
    gather = deformable_attention_core_func_v2(
        method="bilinear_gather",
        value=value,
        value_spatial_shapes=value_spatial_shapes,
        sampling_locations=sampling_locations,
        attention_weights=attention_weights,
        num_points_list=num_points_list,
    )

    torch.testing.assert_close(gather, default, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_deformable_attention_core__half_precision_cpu(
    dtype: torch.dtype,
) -> None:
    torch.manual_seed(0)
    value = torch.randn(1, 16, 2, 4, dtype=dtype)
    sampling_locations = torch.rand(1, 5, 2, 3, 2, dtype=dtype)
    attention_weights = torch.rand(1, 5, 2, 3, dtype=dtype)

    output = deformable_attention_core_func_v2(
        value=value,
        value_spatial_shapes=[(4, 4)],
        sampling_locations=sampling_locations,
        attention_weights=attention_weights,
        num_points_list=[3],
    )
    expected = deformable_attention_core_func_v2(
        value=value.float(),
        value_spatial_shapes=[(4, 4)],
        sampling_locations=sampling_locations.float(),
        attention_weights=attention_weights.float(),
        num_points_list=[3],
    )

    assert output.dtype == dtype
    torch.testing.assert_close(output.float(), expected, atol=0.05, rtol=0.05)


def test_deformable_attention_core__cpu_autocast() -> None:
    torch.manual_seed(0)
    value = torch.randn(1, 16, 2, 4, dtype=torch.bfloat16)
    sampling_locations = torch.rand(1, 5, 2, 3, 2, dtype=torch.bfloat16)
    attention_weights = torch.rand(1, 5, 2, 3)

    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        output = deformable_attention_core_func_v2(
            value=value,
            value_spatial_shapes=[(4, 4)],
            sampling_locations=sampling_locations,
            attention_weights=attention_weights,
            num_points_list=[3],
        )
    expected = deformable_attention_core_func_v2(
        value=value.float(),
        value_spatial_shapes=[(4, 4)],
        sampling_locations=sampling_locations.float(),
        attention_weights=attention_weights,
        num_points_list=[3],
    )

    # The sampled values must stay in fp32.
    assert torch.equal(output, expected)
