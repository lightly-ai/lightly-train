#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from lightly_train._data.yolo_oriented_object_detection_dataset import (
    YOLOOrientedObjectDetectionDataArgs,
    YOLOOrientedObjectDetectionDataset,
)
from lightly_train._task_models.ltdetr_oriented_object_detection.transforms import (
    LTDETROrientedObjectDetectionValTransform,
    LTDETROrientedObjectDetectionValTransformArgs,
)
from lightly_train._transforms.transform import ResizeArgs

from ..helpers import create_yolo_oriented_object_detection_dataset


def _transform(**kwargs: Any) -> LTDETROrientedObjectDetectionValTransform:
    """Returns a transform that keeps the image size by default."""
    args: dict[str, Any] = dict(normalize=None, resize=None, image_size=(32, 32))
    args.update(kwargs)
    transform_args = LTDETROrientedObjectDetectionValTransformArgs(**args)
    transform_args.resolve_auto(model_init_args={})
    return LTDETROrientedObjectDetectionValTransform(transform_args)


class TestYoloOrientedObjectDetectionDataset:
    def test__split_first(self, tmp_path: Path) -> None:
        create_yolo_oriented_object_detection_dataset(
            tmp_path=tmp_path, split_first=True
        )

        args = YOLOOrientedObjectDetectionDataArgs(
            path=tmp_path,
            train="train/images",
            val="val/images",
            names={0: "class_0", 1: "class_1"},
        )

        train_args = args.get_train_args()
        val_args = args.get_val_args()

        train_dataset = YOLOOrientedObjectDetectionDataset(
            dataset_args=train_args,
            transform=_transform(),
            image_info=[
                {
                    "image_path": str(tmp_path / "train/images/0.png"),
                    "label_path": str(tmp_path / "train/labels/0.txt"),
                },
                {
                    "image_path": str(tmp_path / "train/images/1.png"),
                    "label_path": str(tmp_path / "train/labels/1.txt"),
                },
            ],
        )

        val_dataset = YOLOOrientedObjectDetectionDataset(
            dataset_args=val_args,
            transform=_transform(),
            image_info=[
                {
                    "image_path": str(tmp_path / "val/images/0.png"),
                    "label_path": str(tmp_path / "val/labels/0.txt"),
                },
                {
                    "image_path": str(tmp_path / "val/images/1.png"),
                    "label_path": str(tmp_path / "val/labels/1.txt"),
                },
            ],
        )

        sample = train_dataset[0]
        assert sample["image"].dtype == np.float32
        # Oriented bboxes have 5 values: (cx, cy, w, h, angle)
        assert sample["bboxes"].shape == (1, 5)
        assert sample["classes"].shape == (1,)

        sample = val_dataset[0]
        assert sample["image"].dtype == np.float32
        assert sample["bboxes"].shape == (1, 5)
        assert sample["classes"].shape == (1,)

    def test__split_last(self, tmp_path: Path) -> None:
        create_yolo_oriented_object_detection_dataset(
            tmp_path=tmp_path, split_first=False
        )

        args = YOLOOrientedObjectDetectionDataArgs(
            path=tmp_path,
            train="images/train",
            val="images/val",
            names={0: "class_0", 1: "class_1"},
        )

        train_args = args.get_train_args()
        val_args = args.get_val_args()

        train_dataset = YOLOOrientedObjectDetectionDataset(
            dataset_args=train_args,
            transform=_transform(),
            image_info=[
                {
                    "image_path": str(tmp_path / "images/train/0.png"),
                    "label_path": str(tmp_path / "labels/train/0.txt"),
                },
                {
                    "image_path": str(tmp_path / "images/train/1.png"),
                    "label_path": str(tmp_path / "labels/train/1.txt"),
                },
            ],
        )

        val_dataset = YOLOOrientedObjectDetectionDataset(
            dataset_args=val_args,
            transform=_transform(),
            image_info=[
                {
                    "image_path": str(tmp_path / "images/val/0.png"),
                    "label_path": str(tmp_path / "labels/val/0.txt"),
                },
                {
                    "image_path": str(tmp_path / "images/val/1.png"),
                    "label_path": str(tmp_path / "labels/val/1.txt"),
                },
            ],
        )

        sample = train_dataset[0]
        assert sample["image"].dtype == np.float32
        assert sample["bboxes"].shape == (1, 5)
        assert sample["classes"].shape == (1,)

        sample = val_dataset[0]
        assert sample["image"].dtype == np.float32
        assert sample["bboxes"].shape == (1, 5)

    def test__get_item__internal_class_ids(self, tmp_path: Path) -> None:
        create_yolo_oriented_object_detection_dataset(
            tmp_path=tmp_path, split_first=True
        )

        args = YOLOOrientedObjectDetectionDataArgs(
            path=tmp_path,
            train="train/images",
            val="val/images",
            names={0: "class_0", 2: "class_2"},
        )
        expected_mapping = {0: 0, 2: 1}

        train_args = args.get_train_args()
        train_dataset = YOLOOrientedObjectDetectionDataset(
            dataset_args=train_args,
            transform=_transform(),
            image_info=[
                {
                    "image_path": str(tmp_path / "train/images/0.png"),
                    "label_path": str(tmp_path / "train/labels/0.txt"),
                },
                {
                    "image_path": str(tmp_path / "train/images/1.png"),
                    "label_path": str(tmp_path / "train/labels/1.txt"),
                },
            ],
        )

        assert train_dataset.class_id_to_internal_class_id == expected_mapping

    def test__getitem__no_label_file(self, tmp_path: Path) -> None:
        create_yolo_oriented_object_detection_dataset(
            tmp_path=tmp_path, split_first=True, missing_label_indices=[0]
        )

        args = YOLOOrientedObjectDetectionDataArgs(
            path=tmp_path,
            train="train/images",
            val="val/images",
            names={0: "class_0"},
        )

        train_args = args.get_train_args()
        train_dataset = YOLOOrientedObjectDetectionDataset(
            dataset_args=train_args,
            transform=_transform(),
            image_info=[
                {
                    "image_path": str(tmp_path / "train/images/0.png"),
                    "label_path": str(tmp_path / "train/labels/0.txt"),
                },
                {
                    "image_path": str(tmp_path / "train/images/1.png"),
                    "label_path": str(tmp_path / "train/labels/1.txt"),
                },
            ],
        )

        # Should handle missing label file without error
        sample = train_dataset[0]
        assert sample["image"].dtype == np.float32
        assert sample["bboxes"].shape == (0, 5)
        assert sample["classes"].shape == (0,)

    def test__getitem__empty_label_file(self, tmp_path: Path) -> None:
        create_yolo_oriented_object_detection_dataset(
            tmp_path=tmp_path, split_first=True, empty_label_indices=[0]
        )

        args = YOLOOrientedObjectDetectionDataArgs(
            path=tmp_path,
            train="train/images",
            val="val/images",
            names={0: "class_0"},
        )

        train_args = args.get_train_args()
        train_dataset = YOLOOrientedObjectDetectionDataset(
            dataset_args=train_args,
            transform=_transform(),
            image_info=[
                {
                    "image_path": str(tmp_path / "train/images/0.png"),
                    "label_path": str(tmp_path / "train/labels/0.txt"),
                },
                {
                    "image_path": str(tmp_path / "train/images/1.png"),
                    "label_path": str(tmp_path / "train/labels/1.txt"),
                },
            ],
        )

        # Should handle empty label file without error
        sample = train_dataset[0]
        assert sample["image"].dtype == np.float32
        assert sample["bboxes"].shape == (0, 5)
        assert sample["classes"].shape == (0,)

    @pytest.mark.parametrize(
        "corners",
        [
            # 160x60 box, rotated by 30 degrees.
            [
                [145.7180, 34.0192],
                [284.2820, 114.0192],
                [254.2820, 165.9808],
                [115.7180, 85.9808],
            ],
            # Partially outside of the image.
            [[-20.0, 10.0], [40.0, 10.0], [40.0, 40.0], [-20.0, 40.0]],
        ],
    )
    @pytest.mark.parametrize(
        "resize, scale",
        [(None, 1.0), (ResizeArgs(height=100, width=200), 0.5)],
    )
    def test__getitem__corners(
        self,
        tmp_path: Path,
        corners: list[list[float]],
        resize: ResizeArgs | None,
        scale: float,
    ) -> None:
        height, width = 200, 400
        create_yolo_oriented_object_detection_dataset(
            tmp_path=tmp_path, split_first=True, height=height, width=width
        )
        expected = np.array(corners)
        label_path = tmp_path / "train/labels/0.txt"
        normalized = expected / [width, height]
        label_path.write_text(
            "0 " + " ".join(str(x) for x in normalized.flatten().tolist())
        )
        args = YOLOOrientedObjectDetectionDataArgs(
            path=tmp_path, train="train/images", val="val/images", names={0: "class_0"}
        )
        dataset = YOLOOrientedObjectDetectionDataset(
            dataset_args=args.get_train_args(),
            transform=_transform(resize=resize),
            image_info=[
                {
                    "image_path": str(tmp_path / "train/images/0.png"),
                    "label_path": str(label_path),
                }
            ],
        )

        ((cx, cy, w, h, angle),) = dataset[0]["bboxes"]

        cos, sin = np.cos(angle), np.sin(angle)
        offsets = np.array([[-w, -h], [w, -h], [w, h], [-w, h]]) / 2
        result = offsets @ np.array([[cos, sin], [-sin, cos]]) + [cx, cy]
        # The corner order can differ.
        distances = np.linalg.norm(result[:, None] - expected * scale, axis=-1)
        assert distances.min(axis=0).max() < 1e-2
        assert distances.min(axis=1).max() < 1e-2


class TestYOLOOrientedObjectDetectionMmapHash:
    def test_mmap_hash_is_deterministic(self, tmp_path: Path) -> None:
        create_yolo_oriented_object_detection_dataset(
            tmp_path=tmp_path, split_first=True
        )
        args = YOLOOrientedObjectDetectionDataArgs(
            path=tmp_path,
            train="train/images",
            val="val/images",
            names={0: "class_0", 1: "class_1"},
        )
        assert args.train_data_mmap_hash() == args.train_data_mmap_hash()
        assert args.val_data_mmap_hash() == args.val_data_mmap_hash()
