#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from PIL.Image import Image as PILImage
from torch import Tensor

from lightly_train._checkpoint import CheckpointLightlyTrain
from lightly_train._models.embedding_model import EmbeddingModel
from lightly_train._pre_post_processing.image_embedding import (
    ImageEmbeddingBatchOutput,
    ImageEmbeddingPostprocessor,
    ImageEmbeddingPrediction,
    ImageEmbeddingPreprocessor,
)
from lightly_train._task_models.task_model import TaskModel
from lightly_train.types import PathLike

# TODO(Lionel, 12/2026): Make the image size configurable. Pretraining checkpoints do not
# contain an image size, so the default of the embed command is used.
IMAGE_SIZE = (224, 224)


class ImageEmbedding(TaskModel):
    """Embeds images with a pretrained model."""

    model_suffix = "embedding"

    def __init__(
        self,
        *,
        embedding_model: EmbeddingModel,
        image_normalize: dict[str, tuple[float, ...]],
    ) -> None:
        """
        Args:
            embedding_model:
                The pretrained embedding model.
            image_normalize:
                A dict containing normalization statistics with the keys ``"mean"``
                and ``"std"``.
        """
        super().__init__(init_args=locals())
        self.image_size = IMAGE_SIZE
        self.image_normalize = image_normalize
        # Convert to float because checkpoints can contain 16bit/64bit models.
        self.embedding_model = embedding_model.float()
        self.preprocessor = ImageEmbeddingPreprocessor(
            image_size=self.image_size, image_normalize=image_normalize
        )
        self.postprocessor = ImageEmbeddingPostprocessor()

    @classmethod
    def from_pretrain_checkpoint(cls, checkpoint: dict[str, Any]) -> ImageEmbedding:
        """Create the model from a loaded pretraining checkpoint."""
        info = CheckpointLightlyTrain.from_checkpoint_dict(checkpoint)
        return cls(
            embedding_model=info.models.embedding_model,
            image_normalize={
                "mean": info.normalize_args.mean,
                "std": info.normalize_args.std,
            },
        )

    @property
    def embed_dim(self) -> int:
        """Dimension of the embeddings."""
        return self.embedding_model.embed_dim

    def forward(self, images: Tensor) -> ImageEmbeddingBatchOutput:
        return ImageEmbeddingBatchOutput(
            embeddings=self.embedding_model(images).flatten(start_dim=1)
        )

    @torch.no_grad()
    def predict(
        self, image: PathLike | PILImage | Tensor, l2_normalize: bool = True
    ) -> ImageEmbeddingPrediction:
        """Embed a single image.

        The image is resized to 224x224.

        Args:
            image:
                Input image. Can be a path, a PIL image, or a tensor of shape (C, H, W).
            l2_normalize:
                If True, the embedding is L2-normalized to length 1.

        Returns:
            An :class:`ImageEmbeddingPrediction`. Its ``embedding`` attribute has shape
            (D,).
        """
        return self.predict_batch([image], l2_normalize=l2_normalize)[0]

    @torch.no_grad()
    def predict_batch(
        self,
        images: Sequence[PathLike | PILImage | Tensor],
        l2_normalize: bool = True,
    ) -> list[ImageEmbeddingPrediction]:
        """Embed a batch of images.

        The images are resized to 224x224.

        Args:
            images:
                Sequence of input images. Each can be a path, a PIL image, or a
                tensor of shape (C, H, W).
            l2_normalize:
                If True, the embeddings are L2-normalized to length 1.

        Returns:
            A list with one :class:`ImageEmbeddingPrediction` per input image.
        """
        first_param = next(self.parameters())
        batch = self.preprocessor.preprocess(
            images, device=first_param.device, dtype=first_param.dtype
        )
        self._track_inference()
        if self.training:
            self.eval()
        return self.postprocessor.postprocess(self(batch), l2_normalize=l2_normalize)
