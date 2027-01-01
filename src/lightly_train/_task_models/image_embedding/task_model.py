#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal

import torch
from PIL.Image import Image as PILImage
from torch import Tensor
from torch.nn import functional as F

from lightly_train._checkpoint import CheckpointLightlyTrain
from lightly_train._export.export_coreml import CoreMLExportMixin
from lightly_train._export.export_migraphx import MIGraphXExportMixin
from lightly_train._export.export_openvino import (
    OpenVINOExportMixin,
    OpenVINOExportPolicy,
)
from lightly_train._export.export_tensorrt import (
    TensorRTExportMixin,
    TensorRTExportPolicy,
    TensorRTInt8Policy,
)
from lightly_train._export.onnx_helpers import check_model_input_spec_requirements
from lightly_train._models.dinov2_vit.dinov2_vit import DINOv2ViTModelWrapper
from lightly_train._models.embedding_model import EmbeddingModel
from lightly_train._pre_post_processing.image_embedding import (
    ImageEmbeddingBatchOutput,
    ImageEmbeddingPostprocessor,
    ImageEmbeddingPrediction,
    ImageEmbeddingPreprocessor,
)
from lightly_train._task_models.task_model import TaskModel
from lightly_train._task_models.task_model_io import (
    BaseModelOutput,
    ModelInputSpec,
    TensorSpec,
)
from lightly_train.types import PathLike

if TYPE_CHECKING:
    from torch.export import ExportedProgram

# TODO(Lionel, 12/2026): Make the image size configurable. Pretraining checkpoints do not
# contain an image size, so the default of the embed command is used.
IMAGE_SIZE = (224, 224)

# Minimum similarity between the embeddings of the exported and the PyTorch model.
MIN_EXPORT_COSINE_SIMILARITY = 0.999


class ImageEmbedding(
    TaskModel,
    MIGraphXExportMixin,
    TensorRTExportMixin,
    OpenVINOExportMixin,
    CoreMLExportMixin,
):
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

    @property
    def model_input_spec(self) -> ModelInputSpec:
        check_model_input_spec_requirements()
        from torch.export import Dim

        return ModelInputSpec(
            input_specs={
                "images": TensorSpec(
                    shape=(len(self.image_normalize["mean"]), *self.image_size),
                    dtype=torch.float32,
                    is_batched=True,
                )
            },
            input_dynamic_shapes={
                "images": (
                    Dim("batch_size", min=1, max=128),
                    Dim.STATIC,
                    Dim.STATIC,
                    Dim.STATIC,
                )
            },
        )

    def tensorrt_export_policy(
        self, precision: Literal["fp32", "fp16"]
    ) -> TensorRTExportPolicy:
        # TODO(Lionel, 12/2026): Let users select the layers that stay in FP32.
        return TensorRTExportPolicy(strongly_typed=False, fp32_attention_scores=False)

    def tensorrt_int8_policy(self) -> TensorRTInt8Policy:
        return TensorRTInt8Policy()

    def openvino_export_policy(self) -> OpenVINOExportPolicy:
        return OpenVINOExportPolicy()

    def preprocess_calibration_image(self, image: PathLike) -> dict[str, Tensor]:
        return {
            "images": self.preprocessor.preprocess(
                [image], device=torch.device("cpu"), dtype=torch.float32
            )
        }

    def verify_export_outputs(
        self,
        *,
        torch_outputs: BaseModelOutput,
        exported_outputs: BaseModelOutput,
    ) -> None:
        if not isinstance(torch_outputs, ImageEmbeddingBatchOutput) or not isinstance(
            exported_outputs, ImageEmbeddingBatchOutput
        ):
            raise TypeError(
                "ImageEmbedding export verification expects ImageEmbeddingBatchOutput "
                "instances."
            )
        similarity = F.cosine_similarity(
            exported_outputs.embeddings.float().cpu(),
            torch_outputs.embeddings.float().cpu(),
            dim=-1,
        )
        # The comparison is False for NaN.
        if not bool((similarity >= MIN_EXPORT_COSINE_SIMILARITY).all()):
            raise AssertionError(
                'Export validation failed for output "embeddings": Expected a cosine '
                f"similarity of at least {MIN_EXPORT_COSINE_SIMILARITY} to the PyTorch "
                f"model, got {similarity.tolist()}."
            )

    def export(
        self,
        *,
        batch_size: int = 1,
        dynamic_batch_size: bool = True,
        shape_overrides: dict[str, tuple[int | None, ...]] | None = None,
    ) -> ExportedProgram:
        """Capture the model with the strict torch.export API.

        Raises:
            NotImplementedError: If the model has a DINOv2 backbone.
        """
        if isinstance(self.embedding_model.wrapped_model, DINOv2ViTModelWrapper):
            raise NotImplementedError(
                "Exporting image embedding models with a DINOv2 backbone is not "
                "supported yet."
            )
        return super().export(
            batch_size=batch_size,
            dynamic_batch_size=dynamic_batch_size,
            shape_overrides=shape_overrides,
        )

    def forward(self, images: Tensor) -> ImageEmbeddingBatchOutput:
        wrapped_model = self.embedding_model.wrapped_model
        features = wrapped_model.forward_features(images)
        # Pooling channels-last features is exported to ONNX as a loop over a sequence,
        # which MIGraphX does not support.
        features["features"] = features["features"].contiguous()
        x = wrapped_model.forward_pool(features)["pooled_features"]
        x = self.embedding_model.embed_head(x)
        return ImageEmbeddingBatchOutput(embeddings=x.flatten(start_dim=1))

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
