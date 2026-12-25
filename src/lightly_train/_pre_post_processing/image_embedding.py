#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import cast

import torch
from PIL.Image import Image as PILImage
from torch import Tensor
from torch.nn import Module
from torch.nn import functional as F
from torchvision.transforms.v2 import functional as transforms_functional

from lightly_train._data import file_helpers
from lightly_train._pre_post_processing import image_helpers
from lightly_train._task_models.task_model_io import BaseModelOutput
from lightly_train.types import PathLike


@dataclass
class ImageEmbeddingBatchOutput(BaseModelOutput):
    """Raw image embedding model output for a batch.

    Attributes:
        embeddings: Shape ``(B, D)``.
    """

    embeddings: Tensor


@dataclass
class ImageEmbeddingPrediction(BaseModelOutput):
    """Embedding of a single image.

    Attributes:
        embedding: Shape ``(D,)``.
    """

    embedding: Tensor


class ImageEmbeddingPreprocessor(Module):
    """Prepare images for an image embedding model."""

    def __init__(
        self,
        *,
        image_size: tuple[int, int],
        image_normalize: dict[str, tuple[float, ...]],
    ) -> None:
        super().__init__()
        self.image_size = image_size
        self.image_normalize = image_normalize

    def preprocess_image(
        self,
        image: PathLike | PILImage | Tensor,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tensor:
        """Load, scale, and resize a single image to shape ``(C, H, W)``."""
        image_tensor = file_helpers.as_image_tensor(image).to(device)
        image_tensor = image_helpers.to_expected_channels(
            image_tensor, expected_channels=len(self.image_normalize["mean"])
        )
        image_tensor = transforms_functional.to_dtype(
            image_tensor, dtype=dtype, scale=True
        )
        return image_helpers.resize(image_tensor, size=self.image_size)

    def preprocess_batch(self, batch: Tensor) -> Tensor:
        """Normalize a stacked ``(B, C, H, W)`` batch."""
        return cast(
            Tensor,
            transforms_functional.normalize(
                batch,
                mean=list(self.image_normalize["mean"]),
                std=list(self.image_normalize["std"]),
            ),
        )

    def preprocess(
        self,
        images: Sequence[PathLike | PILImage | Tensor],
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tensor:
        """Convert images to a ``(B, C, H, W)`` model input batch.

        Raises:
            ValueError: If ``images`` is empty.
        """
        if not images:
            raise ValueError("images must contain at least one image.")
        return self.preprocess_batch(
            torch.stack(
                [
                    self.preprocess_image(image, device=device, dtype=dtype)
                    for image in images
                ]
            )
        )


class ImageEmbeddingPostprocessor(Module):
    """Convert raw image embedding outputs into per-image predictions."""

    def postprocess(
        self, raw: ImageEmbeddingBatchOutput, *, l2_normalize: bool
    ) -> list[ImageEmbeddingPrediction]:
        """Return one prediction per image.

        Args:
            raw: Raw model output.
            l2_normalize: If True, embeddings are L2-normalized.
        """
        embeddings = raw.embeddings
        if l2_normalize:
            embeddings = F.normalize(embeddings, dim=-1)
        return [ImageEmbeddingPrediction(embedding=row) for row in embeddings]
