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

from PIL.Image import Image as PILImage
from torch import Tensor
from torch.nn import Module
from typing_extensions import Self

from lightly_train._events import tracker
from lightly_train.types import PathLike

_INFERENCE_TYPE_PATTERNS: dict[str, str] = {
    # Must come before "ObjectDetection", the first match is used.
    "OrientedObjectDetection": "oriented_object_detection",
    "ObjectDetection": "object_detection",
    "ImageEmbedding": "embedding",
    "DepthEstimation": "depth_estimation",
    "SemanticSegmentation": "semantic_segmentation",
    "InstanceSegmentation": "instance_segmentation",
    "KeypointDetection": "keypoint_detection",
    "PanopticSegmentation": "panoptic_segmentation",
}


class TaskModel(Module):
    """Base class for task-specific models that the user interacts with.

    Must implement the forward method for inference. Must be pure PyTorch and not rely
    on Fabric or Lightning modules.
    """

    model_suffix: str

    def __init__(
        self,
        init_args: dict[str, Any],
        ignore_args: set[str] | None = None,
    ) -> None:
        """
        Args:
            init_args:
                Arguments used to initialize the model. We save those to make it easy
                to serialize and load the model again.
            ignore_args:
                Arguments in init_args that should be ignored. This is useful to ignore
                arguments that are not relevant for serialization, such as
                `backbone_weights` which is not relevant anymore after the model is
                loaded for the first time.
        """
        super().__init__()
        ignore_args = set() if ignore_args is None else ignore_args
        ignore_args.update({"self", "__class__"})
        unknown_keys = ignore_args - init_args.keys()
        if unknown_keys:
            raise ValueError(
                f"Unknown keys in ignore_args: {unknown_keys}. "
                "Please contact the Lightly team if you encounter this error."
            )
        self._init_args = {k: v for k, v in init_args.items() if k not in ignore_args}

    @classmethod
    def is_supported_model(cls, model: str) -> bool:
        raise NotImplementedError()

    @property
    def init_args(self) -> dict[str, Any]:
        """Returns the arguments used to initialize the model.

        This is useful for serialization of the model.
        """
        return self._init_args

    @property
    def class_path(self) -> str:
        """Returns the class path of the model.

        This is useful for serialization of the model.
        """
        return f"{self.__module__}.{self.__class__.__name__}"

    @property
    def is_deploy_mode(self) -> bool:
        """Whether the model has been transformed for inference deployment."""
        return False

    def deploy(self) -> Self:
        """Put the model in eval mode and optimize it in place for inference when
        supported.
        """
        self.eval()
        return self

    def predict(self, image: PathLike | PILImage | Tensor) -> Any:
        """Returns predictions for the given image.

        Args:
            image:
                The input image as a path, URL, PIL image, or tensor. Tensors must have
                shape (C, H, W).
        """
        raise NotImplementedError()

    def preprocess_image(
        self, image: PathLike | PILImage | Tensor
    ) -> tuple[Tensor, dict[str, Any]]:
        """Per-image preprocessing producing a tensor and metadata.

        Runs once per input. Output tensors across the batch must share the same
        shape so they can be stacked. Kept separate from `preprocess_batch` so
        non-batchable work stays on the host.
        """
        raise NotImplementedError()

    def preprocess_batch(self, batch: Tensor) -> Tensor:
        """Batch-level preprocessing on a stacked (B, C, H, W) tensor.

        Kept separate from `preprocess_image` so this stage could be baked into an
        exported graph (ONNX/TRT) — torchvision.transforms.v2 ops are batch-
        friendly and run on GPU.
        """
        raise NotImplementedError()

    # TODO(Lionel, 12/2026): Remove once every task model's forward returns raw
    # outputs, as the object detection models already do.
    def forward_backend(self, x: Tensor) -> Any:
        """Run the model on a batched input and return raw outputs (pre-postprocess)."""
        raise NotImplementedError()

    def postprocess(
        self,
        raw_outputs: Any,
        metadata: Sequence[object],
        **kwargs: Any,
    ) -> list[Any]:
        """Map raw outputs and per-image metadata into one result dict per image."""
        raise NotImplementedError()

    def predict_batch(
        self,
        images: Sequence[PathLike | PILImage | Tensor],
    ) -> list[Any]:
        """Returns predictions for the given batch of images.

        Args:
            images:
                Sequence of input images. Each can be a path, URL, PIL image, or
                tensor of shape (C, H, W).
        """
        raise NotImplementedError()

    def load_train_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Load the state dict from a training checkpoint."""
        raise NotImplementedError()

    def _track_inference(self) -> None:
        """Track inference event for analytics.

        This method is called at the start of predict() in subclasses. It is wrapped
        in a try/except to ensure tracking errors never affect the user experience.
        """
        try:
            # Derive task type from class name.
            class_name = self.__class__.__name__
            inference_type = "unknown"
            for pattern, itype in _INFERENCE_TYPE_PATTERNS.items():
                if pattern in class_name:
                    inference_type = itype
                    break

            tracker.track_inference_started(
                task_type=inference_type,
                model=self,
            )
        except Exception:
            # Never let tracking errors affect the user experience.
            pass
