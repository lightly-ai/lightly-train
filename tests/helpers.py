#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

import contextlib
import copy
import csv
import inspect
import json
import random
import subprocess
from dataclasses import dataclass, fields
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Generator, Iterable, Literal, Sequence
from unittest import mock

import numpy as np
import torch
import typing_extensions
from albumentations.pytorch.transforms import ToTensorV2
from numpy.typing import DTypeLike, NDArray
from PIL import Image
from torch import Tensor
from torch.nn import AdaptiveAvgPool2d, Conv2d, Module
from torch.utils.data.dataloader import _BaseDataLoaderIter

from lightly_train._checkpoint import (
    Checkpoint,
    CheckpointLightlyTrain,
    CheckpointLightlyTrainModels,
)
from lightly_train._commands import extract_video_frames
from lightly_train._configs.config import PydanticConfig
from lightly_train._data.file_helpers import PYDICOM_GEQ_3_0_0
from lightly_train._methods.dinov2.dinov2 import DINOv2, DINOv2AdamWViTArgs, DINOv2Args
from lightly_train._methods.method import Method
from lightly_train._methods.method_args import MethodArgs
from lightly_train._methods.simclr.simclr import SimCLR, SimCLRArgs
from lightly_train._models import package_helpers
from lightly_train._models.dinov2_vit.dinov2_vit import DINOv2ViTModelWrapper
from lightly_train._models.dinov2_vit.dinov2_vit_src.models.vision_transformer import (
    _vit_test,
)
from lightly_train._models.dinov3.dinov3_convnext import DINOv3VConvNeXtModelWrapper
from lightly_train._models.dinov3.dinov3_src.hub.backbones import (
    _dinov3_convnext_test,
    _dinov3_vit_test,
)
from lightly_train._models.dinov3.dinov3_vit import DINOv3ViTModelWrapper
from lightly_train._models.embedding_model import EmbeddingModel
from lightly_train._models.model_wrapper import (
    ArchitectureInfo,
    ArchitectureInfoGettable,
    ForwardFeaturesOutput,
    ForwardPoolOutput,
    ModelWrapper,
)
from lightly_train._optim.adamw_args import AdamWArgs
from lightly_train._optim.optimizer_args import OptimizerArgs
from lightly_train._optim.trainable_modules import TrainableModules
from lightly_train._scaling import ScalingInfo
from lightly_train._task_models.task_model_io import BaseModelOutput
from lightly_train._transforms import albumentations_helpers
from lightly_train._transforms.transform import MethodTransform, NormalizeArgs
from lightly_train.types import TransformInput, TransformOutput

SUPPORTED_IMAGE_EXTENSIONS = [
    ".bmp",
    ".BMP",
    ".dib",
    ".pcx",
    ".dds",
    ".dcm",
    ".ps",
    ".eps",
    ".gif",
    ".GIF",
    ".png",
    ".PNG",
    ".apng",
    ".jp2",
    ".j2k",
    ".jpc",
    ".jpf",
    ".jpx",
    ".j2c",
    ".icns",
    ".ico",
    ".im",
    ".jfif",
    ".jpe",
    ".jpg",
    ".JPG",
    ".jpeg",
    ".JPEG",
    ".tif",
    ".TIF",
    ".tiff",
    ".TIFF",
    ".pbm",
    ".pgm",
    ".ppm",
    ".pnm",
    ".bw",
    ".rgb",
    ".rgba",
    ".sgi",
    ".tga",
    ".icb",
    ".vda",
    ".vst",
    ".webp",
]


class DummyMethod(Method):
    def __init__(
        self,
        method_args: MethodArgs,
        optimizer_args: OptimizerArgs,
        embedding_model: EmbeddingModel,
        global_batch_size: int,
        num_input_channels: int = 3,
    ):
        super().__init__(
            method_args=method_args,
            optimizer_args=optimizer_args,
            embedding_model=embedding_model,
            global_batch_size=global_batch_size,
            num_input_channels=num_input_channels,
        )
        self.embedding_model = embedding_model
        self.method_args = method_args

    def trainable_modules(self) -> TrainableModules:
        return TrainableModules(modules=[self.embedding_model])

    @staticmethod
    def method_args_cls() -> type[MethodArgs]:
        return MethodArgs


class DummyCustomModel(Module, ModelWrapper):
    def __init__(self, feature_dim: int = 2, stride: int = 1) -> None:
        super().__init__()
        self._feature_dim = feature_dim
        self.conv = Conv2d(
            in_channels=3, out_channels=feature_dim, kernel_size=2, stride=stride
        )
        self.global_pool = AdaptiveAvgPool2d(output_size=(1, 1))

    def feature_dim(self) -> int:
        return self._feature_dim

    # Not typed as ForwardFeaturesOutput to have same interface as users.
    def forward_features(self, x: Tensor) -> ForwardFeaturesOutput:
        return {"features": self.conv(x)}

    # Not typed as ForwardFeaturesOutput -> ForwardPoolOutput to have same interface
    # as users.
    def forward_pool(self, x: ForwardFeaturesOutput) -> ForwardPoolOutput:
        return {"pooled_features": self.global_pool(x["features"])}

    def get_model(self) -> Module:
        return self.conv


class DummyCustomModelWithArchInfo(DummyCustomModel, ArchitectureInfoGettable):
    """DummyCustomModel that also implements ArchitectureInfoGettable for testing."""

    def __init__(self, arch_info: ArchitectureInfo, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._arch_info = arch_info

    def architecture_info(self) -> ArchitectureInfo:
        return self._arch_info


class DummyMethodTransform(MethodTransform):
    def __init__(self) -> None:
        self.transform = ToTensorV2()

    def __call__(self, input: TransformInput) -> TransformOutput:
        return [self.transform(**input)]


def get_method(wrapped_model: ModelWrapper) -> Method:
    return SimCLR(
        method_args=SimCLRArgs(),
        optimizer_args=AdamWArgs(),
        embedding_model=EmbeddingModel(wrapped_model=wrapped_model),
        global_batch_size=2,
        num_input_channels=3,
    )


def get_method_dinov2() -> DINOv2:
    optim_args = DINOv2AdamWViTArgs()
    dinov2_args = DINOv2Args()
    wrapped_model = package_helpers.get_wrapped_model(
        model="dinov2/_vittest14", num_input_channels=3
    )
    dinov2_args.resolve_auto(
        scaling_info=ScalingInfo(dataset_size=1000, epochs=100),
        optimizer_args=optim_args,
        wrapped_model=wrapped_model,
    )
    dinov2 = DINOv2(
        method_args=dinov2_args,
        optimizer_args=optim_args,
        embedding_model=EmbeddingModel(wrapped_model=wrapped_model),
        global_batch_size=2,
        num_input_channels=3,
    )
    return dinov2


def get_checkpoint(
    wrapped_model: ModelWrapper | None = None, dtype: torch.dtype = torch.float32
) -> Checkpoint:
    if wrapped_model is None:
        wrapped_model = DummyCustomModel()
    embedding_model = EmbeddingModel(wrapped_model=wrapped_model).to(dtype)
    method = get_method(wrapped_model=wrapped_model).to(dtype)
    return Checkpoint(
        state_dict=method.state_dict(),
        lightly_train=CheckpointLightlyTrain.from_now(
            models=CheckpointLightlyTrainModels(
                model=wrapped_model.get_model(),
                wrapped_model=wrapped_model,
                embedding_model=embedding_model,
            ),
            normalize_args=NormalizeArgs(),
        ),
    )


def create_image(
    path: Path,
    height: int = 128,
    width: int = 128,
    mode: str | None = "RGB",
    convert_mode: str | None = None,
    dtype: DTypeLike = np.uint8,
    min_value: int = 0,
    max_value: int = 255,
    num_channels: int = 3,
) -> None:
    size = (height, width, num_channels) if num_channels > 0 else (width, height)
    img_np = np.random.uniform(min_value, max_value, size=size)
    img = Image.fromarray(img_np.astype(dtype), mode=mode).convert(mode=convert_mode)
    assert img.height == height
    assert img.width == width
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


def create_dicom_image(path: Path, pixels: NDArray[np.uint16]) -> None:
    """Write a single-frame MONOCHROME2 MR image with 16-bit unsigned pixels."""
    import pydicom
    from pydicom.dataset import FileDataset, FileMetaDataset

    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = pydicom.uid.UID("1.2.840.10008.5.1.4.1.1.4")
    file_meta.MediaStorageSOPInstanceUID = pydicom.uid.generate_uid()
    file_meta.TransferSyntaxUID = pydicom.uid.ExplicitVRLittleEndian
    dataset = FileDataset(str(path), {}, file_meta=file_meta, preamble=b"\0" * 128)
    dataset.SOPClassUID = file_meta.MediaStorageSOPClassUID
    dataset.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID
    dataset.Modality = "MR"
    dataset.Rows, dataset.Columns = pixels.shape
    dataset.SamplesPerPixel = 1
    dataset.PhotometricInterpretation = "MONOCHROME2"
    dataset.BitsAllocated = 16
    dataset.BitsStored = 16
    dataset.HighBit = 15
    dataset.PixelRepresentation = 0
    dataset.PixelData = pixels.astype("<u2").tobytes()
    if not PYDICOM_GEQ_3_0_0:
        # pydicom 2.x needs the encoding on the dataset to write it.
        dataset.is_little_endian = True
        dataset.is_implicit_VR = False
    path.parent.mkdir(parents=True, exist_ok=True)
    dataset.save_as(str(path))


def create_images(
    image_dir: Path,
    files: int | Iterable[str] = 10,
    height: int = 128,
    width: int = 128,
    mode: str | None = "RGB",
    convert_mode: str | None = None,
    num_channels: int = 3,
) -> None:
    image_dir.mkdir(parents=True, exist_ok=True)
    if isinstance(files, int):
        files = [f"{i}.png" for i in range(files)]
    for filename in files:
        create_image(
            path=image_dir / filename,
            height=height,
            width=width,
            mode=mode,
            convert_mode=convert_mode,
            num_channels=num_channels,
        )


def create_semantic_segmentation_mask(
    path: Path,
    height: int = 128,
    width: int = 128,
    num_classes: int = 2,
) -> None:
    mode = "L" if num_classes <= 256 else "I"
    mask_np = np.random.randint(0, num_classes, size=(height, width))
    mask = Image.fromarray(mask_np, mode=mode)
    path.parent.mkdir(parents=True, exist_ok=True)
    mask.save(path)


def create_semantic_segmentation_masks(
    mask_dir: Path,
    files: int | Iterable[str] = 10,
    height: int = 128,
    width: int = 128,
    num_classes: int = 2,
) -> None:
    mask_dir.mkdir(parents=True, exist_ok=True)
    if isinstance(files, int):
        files = [f"{i}.png" for i in range(files)]
    for filename in files:
        create_semantic_segmentation_mask(
            path=mask_dir / filename,
            height=height,
            width=width,
            num_classes=num_classes,
        )


def create_multi_channel_semantic_segmentation_mask(
    path: Path,
    height: int = 128,
    width: int = 128,
    values: Iterable[tuple[int, ...]] | None = None,
    dtype: DTypeLike = np.uint8,
) -> None:
    if values is not None:
        palette = np.array(list(values), dtype=np.uint8)
        idx = np.random.randint(0, len(palette), size=(height, width))
        mask_np = palette[idx]
    else:
        mask_np = np.random.randint(0, 256, size=(height, width, 3), dtype=np.uint8)
    img = Image.fromarray(mask_np.astype(dtype), mode="RGB")
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


def create_multi_channel_semantic_segmentation_masks(
    mask_dir: Path,
    files: int | Iterable[str] = 10,
    height: int = 128,
    width: int = 128,
    values: Iterable[tuple[int, ...]] | None = None,
    dtype: DTypeLike = np.uint8,
) -> None:
    mask_dir.mkdir(parents=True, exist_ok=True)
    if isinstance(files, int):
        files = [f"{i}.png" for i in range(files)]
    for filename in files:
        create_multi_channel_semantic_segmentation_mask(
            path=mask_dir / filename,
            height=height,
            width=width,
            values=values,
            dtype=dtype,
        )


def create_panoptic_segmentation_masks(
    mask_dir: Path,
    annotations_path: Path,
    files: int | Iterable[str] = 10,
    height: int = 128,
    width: int = 128,
    num_classes: int = 2,
) -> None:
    mask_dir.mkdir(parents=True, exist_ok=True)
    if isinstance(files, int):
        files = [f"{i}.png" for i in range(files)]

    annotations = []
    images = []
    for idx, filename in enumerate(files):
        segment_ids = create_panoptic_segmentation_mask(
            path=mask_dir / filename,
            height=height,
            width=width,
        )
        segments_info = []
        for segment_id in segment_ids:
            segments_info.append(
                {
                    "id": int(segment_id),
                    "category_id": int(np.random.randint(0, num_classes)),
                    "area": int(np.random.randint(100, 1000)),
                    # xywh
                    "bbox": [
                        int(np.random.randint(0, width // 2)),
                        int(np.random.randint(0, height // 2)),
                        int(np.random.randint(1, width // 2)),
                        int(np.random.randint(1, height // 2)),
                    ],
                    "iscrowd": 0,
                }
            )
        annotations.append(
            {
                "image_id": idx,
                "file_name": filename,
                "segments_info": segments_info,
            }
        )
        images.append(
            {
                "id": idx,
                "width": width,
                "height": height,
                "file_name": filename,
            }
        )

    categories = []
    for class_id in range(num_classes):
        categories.append(
            {
                "id": class_id,
                "name": f"class_{class_id}",
                "supercategory": "none",
                "isthing": class_id % 2,
                "color": [0, 0, 0],
            }
        )

    panoptic_annotation = {
        "images": images,
        "annotations": annotations,
        "categories": categories,
    }
    annotations_path.parent.mkdir(parents=True, exist_ok=True)
    with open(annotations_path, "w") as f:
        json.dump(panoptic_annotation, f)


def create_panoptic_segmentation_mask(
    path: Path,
    height: int = 128,
    width: int = 128,
) -> list[int]:
    # ids=R+G*256+B*256^2
    max_id = 255 + 255 * 256 + 255 * 256**2
    segment_ids = np.random.randint(0, max_id + 1, size=10)
    mask = np.zeros((height, width, 3), dtype=np.uint8)
    for segment_id in segment_ids:
        rgb = (
            segment_id % 256,
            (segment_id // 256) % 256,
            (segment_id // (256**2)) % 256,
        )
        binary_mask = np.random.randint(0, 2, size=(height, width), dtype=bool)
        mask[binary_mask] = rgb
    img = Image.fromarray(mask, mode="RGB")
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)
    return segment_ids.tolist()  # type: ignore[no-any-return]


def create_video(video_path: Path, n_frames: int = 10) -> None:
    extract_video_frames.assert_ffmpeg_is_installed()
    frame_dir = video_path.parent / video_path.stem
    frame_dir.mkdir(parents=True, exist_ok=True)
    create_images(image_dir=frame_dir, files=n_frames)
    cmd = [
        "ffmpeg",
        "-framerate",
        "1",
        "-i",
        str(frame_dir / "%d.png"),
        "-c:v",
        "libx264",
        "-vf",
        "fps=1",
        "-pix_fmt",
        "yuv420p",
        str(video_path),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def create_videos(
    videos_dir: Path, n_videos: int = 4, n_frames_per_video: int = 10
) -> None:
    extract_video_frames.assert_ffmpeg_is_installed()
    videos_dir.mkdir(parents=True, exist_ok=True)
    for i in range(n_videos):
        create_video(
            video_path=videos_dir / f"video_{i}.mp4",
            n_frames=n_frames_per_video,
        )


def create_normalized_yolo_object_detection_labels(
    labels_dir: Path,
    image_paths: list[Path],
    missing_label_indices: list[int] | None = None,
    empty_label_indices: list[int] | None = None,
) -> None:
    # TODO (Simon, 03/26): Ideally we would also create test instances with less or more than one bounding box.

    if missing_label_indices is None:
        missing_label_indices = []
    if empty_label_indices is None:
        empty_label_indices = []

    for idx, image_path in enumerate(image_paths):
        # Skip creating label file for missing label indices.
        if idx in missing_label_indices:
            continue

        label_path = labels_dir / f"{image_path.stem}.txt"
        with open(label_path, "w") as f:
            # Write empty file for empty label indices.
            if idx not in empty_label_indices:
                f.write("0 0.375 0.5 0.25 0.5\n")


def create_normalized_yolo_instance_segmentation_labels(
    labels_dir: Path,
    image_paths: list[Path],
    missing_label_indices: list[int] | None = None,
    empty_label_indices: list[int] | None = None,
) -> None:
    if missing_label_indices is None:
        missing_label_indices = []
    if empty_label_indices is None:
        empty_label_indices = []

    for idx, image_path in enumerate(image_paths):
        # Skip creating label file for missing label indices.
        if idx in missing_label_indices:
            continue

        label_path = labels_dir / f"{image_path.stem}.txt"
        with open(label_path, "w") as f:
            # Write empty file for empty label indices.
            if idx not in empty_label_indices:
                f.write(
                    "0 0.30 0.30 0.45 0.27 0.49 0.50 0.44 0.70 0.31 0.73 0.26 0.50\n"
                )


def create_normalized_yolo_oriented_object_detection_labels(
    labels_dir: Path,
    image_paths: list[Path],
    missing_label_indices: list[int] | None = None,
    empty_label_indices: list[int] | None = None,
) -> None:
    """Create YOLO oriented object detection label files with 4-corner format.

    Format: class_id x1 y1 x2 y2 x3 y3 x4 y4
    """
    if missing_label_indices is None:
        missing_label_indices = []
    if empty_label_indices is None:
        empty_label_indices = []

    # Sort image paths to ensure consistent ordering
    image_paths = sorted(image_paths, key=lambda p: p.name)

    for idx, image_path in enumerate(image_paths):
        # Skip creating label file for missing label indices.
        if idx in missing_label_indices:
            continue

        label_path = labels_dir / f"{image_path.stem}.txt"
        with open(label_path, "w") as f:
            # Write empty file for empty label indices.
            if idx not in empty_label_indices:
                # 4 corners: top-left, top-right, bottom-right, bottom-left
                f.write("0 0.25 0.25 0.75 0.25 0.75 0.75 0.25 0.75\n")


def create_yolo_object_detection_dataset(
    tmp_path: Path,
    split_first: bool,
    num_files: int = 2,
    height: int = 128,
    width: int = 128,
    missing_label_indices: list[int] | None = None,
    empty_label_indices: list[int] | None = None,
) -> None:
    """Create a minimal YOLO object detection dataset.

    Args:
        split_first: If set to True, the dataset will have the "train" and "val"
            directories at the top level, and the "images" and "labels" directories
            will be nested within them. If set to False, "images" and "labels" will be
            at the top.
        missing_label_indices: List of indices of images that should not have a
            corresponding label file.
        empty_label_indices: List of indices of images that should have an empty
            label file.
    """
    # Define directories.
    if split_first:
        train_images = tmp_path / "train" / "images"
        val_images = tmp_path / "val" / "images"
        train_labels = tmp_path / "train" / "labels"
        val_labels = tmp_path / "val" / "labels"
    else:
        train_images = tmp_path / "images" / "train"
        val_images = tmp_path / "images" / "val"
        train_labels = tmp_path / "labels" / "train"
        val_labels = tmp_path / "labels" / "val"

    # Create directories.
    for dir in [train_images, val_images, train_labels, val_labels]:
        dir.mkdir(parents=True, exist_ok=True)

    # Create images.
    create_images(image_dir=train_images, files=num_files, height=height, width=width)
    create_images(image_dir=val_images, files=num_files, height=height, width=width)

    # Create labels.
    create_normalized_yolo_object_detection_labels(
        labels_dir=train_labels,
        image_paths=list(train_images.glob("*.png")),
        missing_label_indices=missing_label_indices,
        empty_label_indices=empty_label_indices,
    )
    create_normalized_yolo_object_detection_labels(
        labels_dir=val_labels,
        image_paths=list(val_images.glob("*.png")),
        missing_label_indices=missing_label_indices,
        empty_label_indices=empty_label_indices,
    )


def create_yolo_instance_segmentation_dataset(
    tmp_path: Path,
    split_first: bool,
    num_files: int = 2,
    height: int = 128,
    width: int = 128,
    missing_label_indices: list[int] | None = None,
    empty_label_indices: list[int] | None = None,
) -> None:
    """Create a minimal YOLO instance segmentation dataset.

    Args:
        split_first: If set to True, the dataset will have the "train" and "val"
            directories at the top level, and the "images" and "labels" directories
            will be nested within them. If set to False, "images" and "labels" will be
            at the top.
        missing_label_indices: List of indices of images that should not have a
            corresponding label file.
        empty_label_indices: List of indices of images that should have an empty
            label file.
    """
    # Define directories.
    if split_first:
        train_images = tmp_path / "train" / "images"
        val_images = tmp_path / "val" / "images"
        train_labels = tmp_path / "train" / "labels"
        val_labels = tmp_path / "val" / "labels"
    else:
        train_images = tmp_path / "images" / "train"
        val_images = tmp_path / "images" / "val"
        train_labels = tmp_path / "labels" / "train"
        val_labels = tmp_path / "labels" / "val"

    # Create directories.
    for dir in [train_images, val_images, train_labels, val_labels]:
        dir.mkdir(parents=True, exist_ok=True)

    # Create images.
    create_images(image_dir=train_images, files=num_files, height=height, width=width)
    create_images(image_dir=val_images, files=num_files, height=height, width=width)

    # Create labels.
    create_normalized_yolo_instance_segmentation_labels(
        labels_dir=train_labels,
        image_paths=list(train_images.glob("*.png")),
        missing_label_indices=missing_label_indices,
        empty_label_indices=empty_label_indices,
    )
    create_normalized_yolo_instance_segmentation_labels(
        labels_dir=val_labels,
        image_paths=list(val_images.glob("*.png")),
        missing_label_indices=missing_label_indices,
        empty_label_indices=empty_label_indices,
    )


def create_yolo_oriented_object_detection_dataset(
    tmp_path: Path,
    split_first: bool,
    num_files: int = 2,
    height: int = 128,
    width: int = 128,
    missing_label_indices: list[int] | None = None,
    empty_label_indices: list[int] | None = None,
) -> None:
    """Create a minimal YOLO oriented object detection dataset.

    Args:
        split_first: If set to True, the dataset will have the "train" and "val"
            directories at the top level, and the "images" and "labels" directories
            will be nested within them. If set to False, "images" and "labels" will be
            at the top.
        missing_label_indices: List of indices of images that should not have a
            corresponding label file.
        empty_label_indices: List of indices of images that should have an empty
            label file.
    """
    # Define directories.
    if split_first:
        train_images = tmp_path / "train" / "images"
        val_images = tmp_path / "val" / "images"
        train_labels = tmp_path / "train" / "labels"
        val_labels = tmp_path / "val" / "labels"
    else:
        train_images = tmp_path / "images" / "train"
        val_images = tmp_path / "images" / "val"
        train_labels = tmp_path / "labels" / "train"
        val_labels = tmp_path / "labels" / "val"

    # Create directories.
    for dir in [train_images, val_images, train_labels, val_labels]:
        dir.mkdir(parents=True, exist_ok=True)

    # Create images.
    create_images(image_dir=train_images, files=num_files, height=height, width=width)
    create_images(image_dir=val_images, files=num_files, height=height, width=width)

    # Create labels.
    create_normalized_yolo_oriented_object_detection_labels(
        labels_dir=train_labels,
        image_paths=list(train_images.glob("*.png")),
        missing_label_indices=missing_label_indices,
        empty_label_indices=empty_label_indices,
    )
    create_normalized_yolo_oriented_object_detection_labels(
        labels_dir=val_labels,
        image_paths=list(val_images.glob("*.png")),
        missing_label_indices=missing_label_indices,
        empty_label_indices=empty_label_indices,
    )


def create_coco_object_detection_dataset(
    tmp_path: Path,
    num_files: int = 2,
    height: int = 128,
    width: int = 128,
    num_classes: int = 2,
    classes: dict[int, str] | None = None,
    annotations_per_image: list[list[dict[str, Any]]] | None = None,
) -> None:
    """Create a minimal COCO object detection dataset.

    Args:
        classes: Mapping from category id to category name. If None, auto-generated
            from num_classes as {0: "class_0", 1: "class_1", ...}.
        annotations_per_image: Per-image list of partial annotation dicts (without
            "id" and "image_id"). Must have length num_files. If None, defaults to
            one annotation per image with category_id=0 and bbox=[10, 10, 30, 40].
    """
    if classes is None:
        classes = {i: f"class_{i}" for i in range(num_classes)}
    if annotations_per_image is None:
        annotations_per_image = [
            [{"category_id": 0, "bbox": [10, 10, 30, 40]}] for _ in range(num_files)
        ]

    for split in ["train", "val"]:
        image_dir = tmp_path / split
        image_dir.mkdir(parents=True, exist_ok=True)
        create_images(image_dir=image_dir, files=num_files, height=height, width=width)

        image_paths = sorted(image_dir.glob("*.png"))
        categories = [{"id": k, "name": v} for k, v in classes.items()]
        images = []
        annotations = []
        ann_id = 0
        for idx, img_path in enumerate(image_paths):
            images.append(
                {
                    "id": idx,
                    "file_name": img_path.name,
                    "width": width,
                    "height": height,
                }
            )
            for ann in annotations_per_image[idx]:
                annotations.append({"id": ann_id, "image_id": idx, **ann})
                ann_id += 1

        coco_dict = {
            "images": images,
            "annotations": annotations,
            "categories": categories,
        }
        annotations_path = tmp_path / f"{split}.json"
        with open(annotations_path, "w") as f:
            json.dump(coco_dict, f)


def create_coco_instance_segmentation_dataset(
    tmp_path: Path,
    num_files: int = 2,
    height: int = 128,
    width: int = 128,
    num_classes: int = 2,
    annotations_per_image: list[list[dict[str, Any]]] | None = None,
) -> None:
    """Create a minimal COCO instance segmentation dataset.

    Args:
        annotations_per_image: Per-image list of partial annotation dicts (without
            "id" and "image_id"). Must have length num_files. If None, defaults to
            one annotation per image with category_id=0, a bbox, and a polygon.
    """
    if annotations_per_image is None:
        annotations_per_image = [
            [
                {
                    "category_id": 0,
                    "bbox": [10, 10, 30, 40],
                    "segmentation": [[10.0, 10.0, 40.0, 10.0, 40.0, 50.0, 10.0, 50.0]],
                }
            ]
            for _ in range(num_files)
        ]

    classes = {i: f"class_{i}" for i in range(num_classes)}

    for split in ["train", "val"]:
        image_dir = tmp_path / split
        image_dir.mkdir(parents=True, exist_ok=True)
        create_images(image_dir=image_dir, files=num_files, height=height, width=width)

        image_paths = sorted(image_dir.glob("*.png"))
        categories = [{"id": k, "name": v} for k, v in classes.items()]
        images = []
        annotations = []
        ann_id = 0
        for idx, img_path in enumerate(image_paths):
            images.append(
                {
                    "id": idx,
                    "file_name": img_path.name,
                    "width": width,
                    "height": height,
                }
            )
            for ann in annotations_per_image[idx]:
                annotations.append({"id": ann_id, "image_id": idx, **ann})
                ann_id += 1

        coco_dict = {
            "images": images,
            "annotations": annotations,
            "categories": categories,
        }
        annotations_path = tmp_path / f"{split}.json"
        with open(annotations_path, "w") as f:
            json.dump(coco_dict, f)


def create_coco_panoptic_segmentation_dataset(
    tmp_path: Path,
    num_files: int = 2,
    height: int = 128,
    width: int = 128,
    num_classes: int = 2,
) -> None:
    """Create a minimal COCO panoptic segmentation dataset."""
    train_images = tmp_path / "images" / "train"
    val_images = tmp_path / "images" / "val"
    train_masks = tmp_path / "annotations" / "train"
    val_masks = tmp_path / "annotations" / "val"
    train_annotations = tmp_path / "annotations" / "train.json"
    val_annotations = tmp_path / "annotations" / "val.json"

    create_images(image_dir=train_images, files=num_files, height=height, width=width)
    create_images(image_dir=val_images, files=num_files, height=height, width=width)
    create_panoptic_segmentation_masks(
        mask_dir=train_masks,
        annotations_path=train_annotations,
        files=num_files,
        height=height,
        width=width,
        num_classes=num_classes,
    )
    create_panoptic_segmentation_masks(
        mask_dir=val_masks,
        annotations_path=val_annotations,
        files=num_files,
        height=height,
        width=width,
        num_classes=num_classes,
    )


def create_multiclass_image_classification_dataset(
    tmp_path: Path,
    class_names: list[str],
    num_files_per_class: int = 2,
    height: int = 128,
    width: int = 128,
) -> None:
    """Create a minimal image classification dataset."""
    # Define directories.
    train_images = tmp_path / "train"
    val_images = tmp_path / "val"

    # Create directories.
    for dir in [train_images, val_images]:
        dir.mkdir(parents=True, exist_ok=True)

        # Create class directories.
        for class_name in class_names:
            class_dir = dir / class_name
            class_dir.mkdir(parents=True, exist_ok=True)

            # Create images.
            create_images(
                image_dir=class_dir,
                files=num_files_per_class,
                height=height,
                width=width,
            )


def create_multilabel_image_classification_dataset(
    tmp_path: Path,
    classes: dict[int, str],
    *,
    num_files: int = 8,
    height: int = 128,
    width: int = 128,
    csv_image_column: str = "image_path",
    csv_label_column: str = "label",
    csv_label_type: Literal["name", "id"] = "name",
    label_delimiter: str = ",",
) -> None:
    """Create a minimal multi-label image classification dataset with per-split CSVs.

    Creates two splits (`train`, `val`) under `tmp_path`. For each split, generates
    `num_files` images and a corresponding CSV file (`train.csv`, `val.csv`) that maps
    each image path to one or more labels. Labels are randomly sampled per image.

    The images are stored directly under the split directory (no class subfolders).
    Each filename encodes the selected class IDs so tests can verify correctness:
    `img__ids=0-3-7__i=00000.png`.

    The CSV stores labels either as class IDs or class names, joined by `label_delimiter`:
    - If `csv_label_type="id"`: e.g. `"0,3,7"`
    - If `csv_label_type="name"`: e.g. `"class_0,class_3,class_7"`

    Args:
        tmp_path: Base directory where the dataset will be created.
        classes: Mapping from class ID to class name.
        num_files: Number of images (and CSV rows) to create per split.
        height: Height of the generated images in pixels.
        width: Width of the generated images in pixels.
        csv_image_col: Name of the CSV column containing the image path.
        csv_label_col: Name of the CSV column containing the label string.
        csv_label_type: Whether labels in the CSV are class `"name"`s or `"id"`s.
        label_delimiter: Delimiter used to join multiple labels in the CSV label column.

    Returns:
        None. Creates files on disk under `tmp_path`.
    """
    class_ids = sorted(classes.keys())

    for split in ["train", "val"]:
        split_dir = tmp_path / split
        split_dir.mkdir(parents=True, exist_ok=True)

        csv_path = tmp_path / f"{split}.csv"
        with csv_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=[csv_image_column, csv_label_column])
            writer.writeheader()

            for i in range(num_files):
                # Randomly select the number of classes for this sample.
                k = random.randint(1, len(class_ids))

                # Randomly select classes.
                selected_ids = sorted(random.sample(class_ids, k=k))

                # Encode IDs in filename for easy verification in tests.
                ids_in_name = "-".join(map(str, selected_ids))
                image_path = (
                    split_dir / f"img__ids={ids_in_name}__i={i:05d}.png"
                ).resolve()

                # Store the image.
                create_image(path=image_path, height=height, width=width)

                # Prepare the labels in the expected format.
                if csv_label_type == "id":
                    labels_str = label_delimiter.join(map(str, selected_ids))
                else:
                    labels_str = label_delimiter.join(
                        classes[cid] for cid in selected_ids
                    )

                # Add a row to the csv file.
                writer.writerow(
                    {
                        csv_image_column: str(image_path),
                        csv_label_column: labels_str,
                    }
                )


def assert_same_params(
    a: type[PydanticConfig] | Callable,  # type: ignore[type-arg]
    b: type[PydanticConfig] | Callable,  # type: ignore[type-arg]
    assert_type: bool = True,
    assert_required: bool = True,
    assert_default: bool = True,
) -> None:
    """Assert that the parameters of a PydanticConfig and a function are the same."""

    @dataclass
    class ParamInfo:
        name: str
        required: bool
        default: Any
        type: Any

    def _get_config_params(config: type[PydanticConfig]) -> dict[str, ParamInfo]:
        fields = config.model_fields
        type_hints = typing_extensions.get_type_hints(config)
        return {
            name: ParamInfo(
                name=name,
                required=field.is_required(),
                default=field.get_default(),
                type=type_hints[name],
            )
            for name, field in fields.items()
        }

    def _get_fn_params(fn: Callable) -> dict[str, ParamInfo]:  # type: ignore[type-arg]
        signature = inspect.signature(fn)
        type_hints = typing_extensions.get_type_hints(fn)
        return {
            name: ParamInfo(
                name=name,
                required=param.default is inspect.Parameter.empty,
                default=param.default,
                type=type_hints[name],
            )
            for name, param in signature.parameters.items()
        }

    def _get_params(obj: type[PydanticConfig] | Any) -> dict[str, ParamInfo]:
        if inspect.isclass(obj) and issubclass(obj, PydanticConfig):
            return _get_config_params(obj)
        return _get_fn_params(obj)

    a_params = _get_params(a)
    b_params = _get_params(b)

    # Check that both have the same parameter names.
    assert a_params.keys() == b_params.keys()

    if assert_type:
        a_types = {a.name: a.type for a in a_params.values()}
        b_types = {b.name: b.type for b in b_params.values()}
        assert a_types == b_types
    if assert_required:
        a_required = {a.name for a in a_params.values() if a.required}
        b_required = {b.name for b in b_params.values() if b.required}
        assert a_required == b_required
    if assert_default:
        a_defaults = {a.name: a.default for a in a_params.values() if not a.required}
        b_defaults = {b.name: b.default for b in b_params.values() if not b.required}
        assert a_defaults == b_defaults


def dummy_dinov2_vit_model(patch_size: int = 2, **kwargs: Any) -> DINOv2ViTModelWrapper:
    return DINOv2ViTModelWrapper(model=_vit_test(patch_size, **kwargs))


def dummy_dinov3_vit_model(patch_size: int = 2, **kwargs: Any) -> DINOv3ViTModelWrapper:
    return DINOv3ViTModelWrapper(
        model=_dinov3_vit_test(patch_size=patch_size, **kwargs)
    )


def dummy_dinov3_convnext_model(**kwargs: Any) -> DINOv3VConvNeXtModelWrapper:
    return DINOv3VConvNeXtModelWrapper(model=_dinov3_convnext_test(**kwargs))


def assert_onnx_outputs_close(
    onnx_outputs: Sequence[np.ndarray],
    torch_outputs: Sequence[Tensor] | BaseModelOutput,
    *,
    atol: float = 5e-3,
    rtol: float = 1e-1,
    min_close_fraction: float = 0.95,
) -> None:
    """Assert ONNX Runtime outputs match a PyTorch reference for LT-DETR exports.

    The LT-DETR postprocessors apply a top-k over queries, so the per-query order
    is not stable across backends when scores are near-tied. Float outputs are
    therefore compared after summing over the query dim (dim=1), which makes the
    comparison order-invariant, and integer ``labels`` are compared as sorted
    multisets. This mirrors the summing done by the model's own
    ``export_onnx(verify=True)`` check.

    Args:
        onnx_outputs:
            Outputs from ``onnxruntime.InferenceSession.run``, in the model's
            ``get_export_output_names`` order.
        torch_outputs:
            Reference outputs from the eager model's ``forward``, same order.
        atol:
            Absolute tolerance for the float comparison.
        rtol:
            Relative tolerance for the float comparison.
        min_close_fraction:
            Minimum fraction of elements that must be close for float outputs.
    """
    if isinstance(torch_outputs, BaseModelOutput):
        torch_outputs = [
            getattr(torch_outputs, field.name) for field in fields(torch_outputs)
        ]
    assert len(onnx_outputs) == len(torch_outputs)
    for onnx_out, torch_out in zip(onnx_outputs, torch_outputs):
        onnx_tensor = torch.from_numpy(onnx_out)
        assert onnx_tensor.shape == torch_out.shape
        if torch_out.is_floating_point():
            onnx_summed = onnx_tensor.float().sum(dim=1)
            torch_summed = torch_out.float().sum(dim=1)
            close = torch.isclose(onnx_summed, torch_summed, atol=atol, rtol=rtol)
            assert close.float().mean() > min_close_fraction
        else:
            assert np.array_equal(
                np.sort(onnx_out.ravel()), np.sort(torch_out.numpy().ravel())
            )


def normalized_keypoints_for_testing(
    num_keypoints: int, num_dims: int = 3
) -> tuple[list[list[float]], list[int]]:
    """Returns deterministic normalized keypoints and visibility flags for one instance.

    - ``num_dims == 3``: visibility cycles 2, 1, 0 so every case is exercised, and
      unlabeled keypoints sit at (0, 0) as both real formats store them.
    - ``num_dims == 2``: the format carries no visibility, so all keypoints are visible.
    """
    keypoints = []
    visibility = []
    for i in range(num_keypoints):
        vis = 2 if num_dims == 2 else (2, 1, 0)[i % 3]
        if vis == 0:
            keypoints.append([0.0, 0.0])
        else:
            # Keep the coordinates inside [0, 1] for any number of keypoints.
            keypoints.append([0.30 + 0.05 * (i % 8), 0.35 + 0.05 * (i % 8)])
        visibility.append(vis)
    return keypoints, visibility


def create_normalized_yolo_keypoint_detection_labels(
    labels_dir: Path,
    image_paths: list[Path],
    num_keypoints: int = 3,
    num_dims: int = 3,
    missing_label_indices: list[int] | None = None,
    empty_label_indices: list[int] | None = None,
) -> None:
    """Create YOLO pose label files.

    One line per instance: class_id x_center y_center width height followed by
    num_keypoints keypoints of num_dims values each.
    """
    if missing_label_indices is None:
        missing_label_indices = []
    if empty_label_indices is None:
        empty_label_indices = []

    keypoints, visibility = normalized_keypoints_for_testing(
        num_keypoints=num_keypoints, num_dims=num_dims
    )
    values: list[float] = [0, 0.375, 0.5, 0.25, 0.5]
    for point, vis in zip(keypoints, visibility):
        values.extend(point)
        if num_dims == 3:
            values.append(vis)
    line = " ".join(f"{value:g}" for value in values)

    for idx, image_path in enumerate(image_paths):
        # Skip creating label file for missing label indices.
        if idx in missing_label_indices:
            continue

        label_path = labels_dir / f"{image_path.stem}.txt"
        with open(label_path, "w") as f:
            # Write empty file for empty label indices.
            if idx not in empty_label_indices:
                f.write(f"{line}\n")


def create_yolo_keypoint_detection_dataset(
    tmp_path: Path,
    split_first: bool,
    num_files: int = 2,
    height: int = 128,
    width: int = 128,
    num_keypoints: int = 3,
    num_dims: int = 3,
    missing_label_indices: list[int] | None = None,
    empty_label_indices: list[int] | None = None,
) -> None:
    """Create a minimal YOLO keypoint detection dataset.

    Args:
        split_first: If set to True, the dataset will have the "train" and "val"
            directories at the top level, and the "images" and "labels" directories
            will be nested within them. If set to False, "images" and "labels" will be
            at the top.
        missing_label_indices: List of indices of images that should not have a
            corresponding label file.
        empty_label_indices: List of indices of images that should have an empty
            label file.
    """
    # Define directories.
    if split_first:
        train_images = tmp_path / "train" / "images"
        val_images = tmp_path / "val" / "images"
        train_labels = tmp_path / "train" / "labels"
        val_labels = tmp_path / "val" / "labels"
    else:
        train_images = tmp_path / "images" / "train"
        val_images = tmp_path / "images" / "val"
        train_labels = tmp_path / "labels" / "train"
        val_labels = tmp_path / "labels" / "val"

    # Create directories.
    for dir in [train_images, val_images, train_labels, val_labels]:
        dir.mkdir(parents=True, exist_ok=True)

    # Create images.
    create_images(image_dir=train_images, files=num_files, height=height, width=width)
    create_images(image_dir=val_images, files=num_files, height=height, width=width)

    # Create labels.
    for labels_dir, images_dir in [
        (train_labels, train_images),
        (val_labels, val_images),
    ]:
        create_normalized_yolo_keypoint_detection_labels(
            labels_dir=labels_dir,
            image_paths=sorted(images_dir.glob("*.png")),
            num_keypoints=num_keypoints,
            num_dims=num_dims,
            missing_label_indices=missing_label_indices,
            empty_label_indices=empty_label_indices,
        )


def create_coco_keypoint_detection_dataset(
    tmp_path: Path,
    num_files: int = 2,
    height: int = 128,
    width: int = 128,
    num_classes: int = 1,
    classes: dict[int, str] | None = None,
    num_keypoints: int = 3,
    keypoint_names: dict[int, list[str]] | None = None,
    skeleton: dict[int, list[list[int]]] | None = None,
    annotations_per_image: list[list[dict[str, Any]]] | None = None,
) -> None:
    """Create a minimal COCO keypoint detection dataset.

    Args:
        classes: Category id to category name. None auto-generates
            {0: "class_0", 1: "class_1", ...} from num_classes.
        num_keypoints: Keypoints per instance, used for the default keypoint names and
            annotations.
        keypoint_names: Category id to that category's keypoint names. None gives every
            category ["keypoint_0", ...]. An empty list gives no "keypoints" field at
            all, as in a COCO file mixing keypoint and non-keypoint categories.
        skeleton: Category id to that category's skeleton, one-based as in COCO. None
            gives every category with keypoint names a chain [[1, 2], [2, 3], ...].
        annotations_per_image: Per-image partial annotation dicts, without "id" and
            "image_id". Must have length num_files. None gives one annotation per image
            with category_id=0, bbox=[10, 10, 30, 40] and keypoints from num_keypoints.
    """
    if classes is None:
        classes = {i: f"class_{i}" for i in range(num_classes)}
    if keypoint_names is None:
        keypoint_names = {
            class_id: [f"keypoint_{i}" for i in range(num_keypoints)]
            for class_id in classes
        }
    if skeleton is None:
        skeleton = {
            class_id: [[i + 1, i + 2] for i in range(len(names) - 1)]
            for class_id, names in keypoint_names.items()
            if names
        }
    if annotations_per_image is None:
        keypoints, visibility = normalized_keypoints_for_testing(
            num_keypoints=num_keypoints
        )
        flat_keypoints: list[float] = []
        for point, vis in zip(keypoints, visibility):
            # The COCO format stores keypoints in pixels.
            flat_keypoints.extend(
                [point[0] * width, point[1] * height, vis] if vis else [0, 0, 0]
            )
        num_labeled = sum(1 for vis in visibility if vis)
        annotations_per_image = [
            [
                {
                    "category_id": 0,
                    "bbox": [10, 10, 30, 40],
                    "keypoints": flat_keypoints,
                    "num_keypoints": num_labeled,
                    "iscrowd": 0,
                }
            ]
            for _ in range(num_files)
        ]

    for split in ["train", "val"]:
        image_dir = tmp_path / split
        image_dir.mkdir(parents=True, exist_ok=True)
        create_images(image_dir=image_dir, files=num_files, height=height, width=width)

        image_paths = sorted(image_dir.glob("*.png"))
        categories: list[dict[str, Any]] = []
        for class_id, class_name in classes.items():
            category: dict[str, Any] = {"id": class_id, "name": class_name}
            if keypoint_names.get(class_id):
                category["keypoints"] = keypoint_names[class_id]
                if skeleton.get(class_id):
                    category["skeleton"] = skeleton[class_id]
            categories.append(category)

        images = []
        annotations = []
        ann_id = 0
        for idx, img_path in enumerate(image_paths):
            images.append(
                {
                    "id": idx,
                    "file_name": img_path.name,
                    "width": width,
                    "height": height,
                }
            )
            for ann in annotations_per_image[idx]:
                annotations.append({"id": ann_id, "image_id": idx, **ann})
                ann_id += 1

        coco_dict = {
            "images": images,
            "annotations": annotations,
            "categories": categories,
        }
        annotations_path = tmp_path / f"{split}.json"
        with open(annotations_path, "w") as f:
            json.dump(coco_dict, f)


def transform_in_workers(
    transform: Callable[[Any], Any], input: Any, worker_seeds: Sequence[int] = (0, 1, 2)
) -> list[list[Any]]:
    """Applies the transform repeatedly to the same input in simulated workers.

    Every worker gets a copy of the transform, as in a dataloader. Doesn't start
    processes because this is slow on Windows.

    Returns:
        The outputs of each worker.
    """
    outputs = []
    for seed in worker_seeds:
        worker_transform = copy.deepcopy(transform)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        with mock.patch.object(
            albumentations_helpers,
            "get_worker_info",
            return_value=SimpleNamespace(seed=seed),
        ):
            outputs.append([worker_transform(input) for _ in range(4)])
    return outputs


def assert_all_different(values: Sequence[Any]) -> None:
    for i, value in enumerate(values):
        assert value not in values[:i]


@contextlib.contextmanager
def record_train_dataloader_seeds() -> Generator[list[int], None, None]:
    """Records the base seed of every train dataloader iterator.

    The seeds of the workers are derived from the base seed.
    """
    seeds: list[int] = []
    original_init = _BaseDataLoaderIter.__init__

    def init(self: Any, loader: Any) -> None:
        original_init(self, loader)
        # Only train dataloaders drop the last batch.
        if loader.drop_last:
            seeds.append(self._base_seed)

    with mock.patch.object(_BaseDataLoaderIter, "__init__", init):
        yield seeds
