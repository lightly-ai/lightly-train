#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

# Disable CV2 threads to avoid slowdowns when used inside a dataloader with many workers.
# For details, see https://github.com/albumentations-team/albumentations/issues/1246
# cv2 is not added to the pyproject.toml dependencies to not require a specific
# distribution. However albumentations requires it, thus making sure that at least
# one distribution is available.
# See https://github.com/albumentations-team/albumentations/blob/e3b47b3a127f92541cfeb16abbb44a6f8bf79cc8/setup.py#L11C1-L17C1
import cv2

cv2.setNumThreads(0)

# Disable beta transforms warning by torchvision.
# See https://stackoverflow.com/questions/77279407
# TODO(Philipp, 09/24): Remove this once the warning is removed.
import torchvision

torchvision.disable_beta_transforms_warning()

# Disable albumentations update check.
import os

os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"

from lightly_train._commands.benchmark_task import benchmark_object_detection
from lightly_train._commands.benchmark_types import (
    BenchmarkResult,
    BenchmarkStatistics,
    DescriptiveStatistics,
)
from lightly_train._commands.common_helpers import ModelFormat, ModelPart
from lightly_train._commands.embed import embed
from lightly_train._commands.export import export
from lightly_train._commands.export_task import export_onnx
from lightly_train._commands.predict_task import predict_semantic_segmentation
from lightly_train._commands.train import pretrain, train
from lightly_train._commands.train_task import (
    train_image_classification,
    train_image_classification_multihead,
    train_instance_segmentation,
    train_keypoint_detection,
    train_object_detection,
    train_oriented_object_detection,
    train_panoptic_segmentation,
    train_semantic_segmentation,
    train_semantic_segmentation_multihead,
)
from lightly_train._embedding.embedding_format import EmbeddingFormat
from lightly_train._methods.method_helpers import list_methods
from lightly_train._models.package_helpers import list_model_names as list_models
from lightly_train._task_models.task_model_helpers import (
    load_model,
    load_model_from_checkpoint,
)

__all__ = [
    "benchmark_object_detection",
    "BenchmarkResult",
    "BenchmarkStatistics",
    "DescriptiveStatistics",
    "embed",
    "EmbeddingFormat",
    "export_onnx",
    "export",
    "list_methods",
    "list_models",
    "load_model_from_checkpoint",
    "load_model",
    "ModelFormat",
    "ModelPart",
    "predict_semantic_segmentation",
    "pretrain",
    "train_image_classification",
    "train_image_classification_multihead",
    "train_instance_segmentation",
    "train_keypoint_detection",
    "train_panoptic_segmentation",
    "train_object_detection",
    "train_oriented_object_detection",
    "train_semantic_segmentation",
    "train_semantic_segmentation_multihead",
    "train",
]

__version__ = "0.19.0"
