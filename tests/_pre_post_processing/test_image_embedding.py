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

from lightly_train._pre_post_processing.image_embedding import (
    ImageEmbeddingBatchOutput,
    ImageEmbeddingPostprocessor,
    ImageEmbeddingPreprocessor,
)


class TestImageEmbeddingPreprocessor:
    def test_preprocess(self) -> None:
        preprocessor = ImageEmbeddingPreprocessor(
            image_size=(8, 12),
            image_normalize={"mean": (0.5, 0.5, 0.5), "std": (0.5, 0.5, 0.5)},
        )
        images = [
            torch.zeros(3, 20, 10, dtype=torch.uint8),
            torch.full((1, 5, 7), 255, dtype=torch.uint8),
        ]
        batch = preprocessor.preprocess(
            images, device=torch.device("cpu"), dtype=torch.float32
        )
        assert batch.shape == (2, 3, 8, 12)
        torch.testing.assert_close(batch[0], torch.full((3, 8, 12), -1.0))
        torch.testing.assert_close(batch[1], torch.full((3, 8, 12), 1.0))

    def test_preprocess__empty(self) -> None:
        preprocessor = ImageEmbeddingPreprocessor(
            image_size=(8, 8), image_normalize={"mean": (0.0,), "std": (1.0,)}
        )
        with pytest.raises(ValueError, match="at least one image"):
            preprocessor.preprocess([], device=torch.device("cpu"), dtype=torch.float32)


class TestImageEmbeddingPostprocessor:
    def test_postprocess(self) -> None:
        raw = ImageEmbeddingBatchOutput(embeddings=torch.tensor([[3.0, 4.0], [0, 2]]))
        predictions = ImageEmbeddingPostprocessor().postprocess(raw, l2_normalize=False)
        assert [p.embedding.tolist() for p in predictions] == [[3.0, 4.0], [0.0, 2.0]]

    def test_postprocess__l2_normalize(self) -> None:
        raw = ImageEmbeddingBatchOutput(embeddings=torch.tensor([[3.0, 4.0], [0, 2]]))
        predictions = ImageEmbeddingPostprocessor().postprocess(raw, l2_normalize=True)
        torch.testing.assert_close(predictions[0].embedding, torch.tensor([0.6, 0.8]))
        torch.testing.assert_close(predictions[1].embedding, torch.tensor([0.0, 1.0]))
