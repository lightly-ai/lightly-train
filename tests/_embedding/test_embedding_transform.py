#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

import numpy as np
import pytest

from lightly_train._embedding.embedding_transform import EmbeddingTransform


class TestEmbeddingTransform:
    @pytest.mark.parametrize("dtype", [np.uint8, np.float32])
    def test___call____dtype(self, dtype: type[np.uint8] | type[np.float32]) -> None:
        mean = (0.4, 0.5, 0.6)
        std = (0.2, 0.25, 0.3)
        image = np.random.randint(0, 256, (16, 16, 3), dtype=np.uint8)
        scaled = (image / 255).astype(np.float32)
        transform = EmbeddingTransform(image_size=16, mean=mean, std=std)

        out = transform({"image": image if dtype == np.uint8 else scaled})[0]["image"]

        expected = (scaled - np.array(mean)) / np.array(std)
        np.testing.assert_allclose(out.permute(1, 2, 0).numpy(), expected, atol=1e-5)
