#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

import functools
import itertools
import json
import logging
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any, ClassVar, Literal

import numpy as np
import pydantic
from pydantic import Field, model_validator
from typing_extensions import Self

from lightly_train._configs.config import PydanticConfig
from lightly_train._data import (
    data_helpers,
    file_helpers,
    keypoint_helpers,
    label_helpers,
    yolo_helpers,
)
from lightly_train._data.task_data_args import TaskDataArgs
from lightly_train._data.task_dataset import TaskDataset, TaskDatasetArgs
from lightly_train._transforms.ltdetr_transforms.keypoint_detection import (
    LTDETRKeypointDetectionCollateFunction,
    LTDETRKeypointDetectionTransformInput,
    LTDETRKeypointDetectionTransformOutput,
)
from lightly_train._transforms.task_transform import TaskCollateFunction
from lightly_train.types import KeypointDetectionDatasetItem, PathLike

logger = logging.getLogger(__name__)


class KeypointDetectionDataset(TaskDataset):
    batch_collate_fn_cls: ClassVar[type[TaskCollateFunction]] = (
        LTDETRKeypointDetectionCollateFunction
    )

    dataset_args: (  # type: ignore[assignment]
        COCOKeypointDetectionDatasetArgs | YOLOKeypointDetectionDatasetArgs
    )

    def __getitem__(self, index: int) -> KeypointDetectionDatasetItem:
        image_info = self.image_info[index]
        image_path = Path(image_info["image_path"])
        if not image_path.exists():
            raise FileNotFoundError(f"Image file '{image_path}' does not exist.")
        image = file_helpers.open_image_numpy(image_path)
        height, width = image.shape[:2]

        bboxes = json.loads(image_info["bboxes"])
        num_instances = len(bboxes)
        num_keypoints = self.dataset_args.num_keypoints
        transform_input: LTDETRKeypointDetectionTransformInput = {
            "image": image,
            "bboxes": np.array(bboxes, dtype=np.float64).reshape(num_instances, 4),
            "class_labels": np.array(
                json.loads(image_info["class_labels"]), dtype=np.int64
            ),
            "keypoints": np.array(
                json.loads(image_info["keypoints"]), dtype=np.float64
            ).reshape(num_instances, num_keypoints, 2),
            "keypoint_visibility": np.array(
                json.loads(image_info["keypoint_visibility"]), dtype=np.int64
            ).reshape(num_instances, num_keypoints),
            "areas": np.array(json.loads(image_info["areas"]), dtype=np.float64),
        }
        transformed: LTDETRKeypointDetectionTransformOutput = self.transform(
            transform_input
        )
        return {
            "image_path": str(image_path),
            "image": transformed["image"],
            "bboxes": transformed["bboxes"],
            "classes": transformed["class_labels"],
            "keypoints": transformed["keypoints"],
            "keypoint_visibility": transformed["keypoint_visibility"],
            "areas": transformed["areas"],
            "original_size": (width, height),
        }


class YOLOKeypointDetectionDataArgs(TaskDataArgs):
    """Data arguments for a YOLO-format keypoint detection dataset.

    Labels are ``.txt`` files in a ``labels`` directory mirroring ``images``. One line
    per instance: ``class_id x_center y_center width height`` followed by
    ``kpt_shape[0]`` keypoints of ``kpt_shape[1]`` values each, normalized to [0, 1].
    """

    format: Literal["yolo"] = "yolo"
    path: PathLike
    train: PathLike
    val: PathLike
    test: PathLike | None = None
    """Accepted for compatibility with YOLO data configs.

    Task training consumes only train and val.
    """
    names: dict[int, str]
    kpt_shape: tuple[int, int] = Field(strict=False)
    """``[num_keypoints, num_dims]``. ``num_dims`` is 2 for (x, y) or 3 for
    (x, y, visibility)."""
    flip_idx: list[int] | None = None
    """Optional keypoint mapping for horizontal flips.

    ``flip_idx[i]`` is the index keypoint ``i`` takes after a flip, e.g. ``[0, 2, 1]``
    for ``[nose, left_eye, right_eye]``. Horizontal flips must be disabled when this
    is omitted.
    """
    kpt_names: dict[int, list[str]] | None = None
    """Optional keypoint names per class ID."""
    kpt_oks_sigmas: list[float] | None = Field(default=None, strict=False)
    """Optional per-keypoint tolerance for the OKS metric and loss.

    Larger is more forgiving. One positive value per keypoint. Defaults to the COCO
    values for 17 keypoints and to ``1 / num_keypoints`` otherwise.
    """
    ignore_classes: set[int] | None = Field(default=None, strict=False)
    skip_if_label_file_missing: bool = False

    @pydantic.field_validator("train", "val", mode="after")
    def validate_paths(cls, v: PathLike) -> Path:
        v = Path(v)
        if "images" not in v.parts:
            raise ValueError(f"Expected path to include 'images' directory, got {v}.")
        return v

    @model_validator(mode="after")
    def validate_keypoint_config(self) -> Self:
        num_keypoints, _ = keypoint_helpers.validate_kpt_shape(self.kpt_shape)
        keypoint_helpers.validate_flip_idx(self.flip_idx, num_keypoints)
        keypoint_helpers.validate_kpt_names(self.kpt_names, num_keypoints)
        keypoint_helpers.validate_kpt_oks_sigmas(self.kpt_oks_sigmas, num_keypoints)
        return self

    @property
    def num_keypoints(self) -> int:
        """Returns the number of keypoints per instance."""
        return self.kpt_shape[0]

    @property
    def oks_sigmas(self) -> list[float]:
        """Returns the OKS tolerance per keypoint."""
        return keypoint_helpers.resolve_oks_sigmas(
            self.kpt_oks_sigmas, num_keypoints=self.num_keypoints
        )

    def resolve_data_paths(self, base_dir: Path) -> None:
        self.path = data_helpers.resolve_path(self.path, base_dir=base_dir)

    def train_data_mmap_hash(self) -> str:
        return str(
            (
                (Path(self.path) / self.train).resolve(),
                self.names,
                self.kpt_shape,
                self.flip_idx,
                self.kpt_names,
                self.kpt_oks_sigmas,
                sorted(self.ignore_classes) if self.ignore_classes else None,
                self.skip_if_label_file_missing,
            )
        )

    def val_data_mmap_hash(self) -> str:
        return str(
            (
                (Path(self.path) / self.val).resolve(),
                self.names,
                self.kpt_shape,
                self.flip_idx,
                self.kpt_names,
                self.kpt_oks_sigmas,
                sorted(self.ignore_classes) if self.ignore_classes else None,
                self.skip_if_label_file_missing,
            )
        )

    @property
    def included_classes(self) -> dict[int, str]:
        """Returns included classes."""
        ignore_classes = set() if self.ignore_classes is None else self.ignore_classes
        return {
            class_id: class_name
            for class_id, class_name in self.names.items()
            if class_id not in ignore_classes
        }

    @property
    def num_included_classes(self) -> int:
        return len(self.included_classes)

    def _get_args(
        self, mode: Literal["train", "val"]
    ) -> YOLOKeypointDetectionDatasetArgs:
        image_dir, label_dir = yolo_helpers.get_image_and_labels_dirs(
            path=Path(self.path),
            train=Path(self.train),
            val=Path(self.val),
            test=Path(self.test) if self.test else None,
            mode=mode,
        )
        assert image_dir is not None
        assert label_dir is not None
        num_keypoints, num_dims = keypoint_helpers.validate_kpt_shape(self.kpt_shape)
        return YOLOKeypointDetectionDatasetArgs(
            image_dir=image_dir,
            label_dir=label_dir,
            classes=self.names,
            num_keypoints=num_keypoints,
            num_dims=num_dims,
            ignore_classes=self.ignore_classes,
            skip_if_label_file_missing=self.skip_if_label_file_missing,
        )

    def get_train_args(self) -> YOLOKeypointDetectionDatasetArgs:
        """Returns dataset args for the training split."""
        return self._get_args(mode="train")

    def get_val_args(self) -> YOLOKeypointDetectionDatasetArgs:
        """Returns dataset args for the validation split."""
        return self._get_args(mode="val")


class YOLOKeypointDetectionDatasetArgs(TaskDatasetArgs):
    """Dataset arguments for a single split of a YOLO keypoint detection dataset."""

    image_dir: Path
    label_dir: Path
    classes: dict[int, str]
    num_keypoints: int
    num_dims: int
    ignore_classes: set[int] | None
    skip_if_label_file_missing: bool

    def list_image_info(self) -> Iterable[dict[str, str]]:
        """Yields image info dicts for each image in the image directory.

        - Bboxes are (x_center, y_center, width, height), keypoints are (x, y).
        - Both are already normalized by the YOLO format.
        - Keypoints are not clipped to [0, 1]: one annotated outside the frame keeps
          its position, so transforms can decide what to do with it. Exception: with
          ``kpt_shape`` [K, 2] a negative coordinate marks an unlabeled keypoint, as
          in Ultralytics.
        - Keypoints with visibility 0 sit at (0, 0) and must not be read.
        - Areas are relative to the image area. Missing areas are estimated from the
          bbox.
        - Instances with a degenerate bbox get one derived from their labeled
          keypoints. Instances with neither are dropped.
        """
        class_id_to_internal_class_id = (
            label_helpers.get_class_id_to_internal_class_id_mapping(
                class_ids=self.classes.keys(),
                ignore_classes=self.ignore_classes,
            )
        )
        num_dropped = 0
        for image_filename in file_helpers.list_image_filenames_from_dir(
            image_dir=self.image_dir
        ):
            image_filepath = self.image_dir / image_filename
            label_filepath = (self.label_dir / image_filename).with_suffix(".txt")

            if label_filepath.exists():
                bboxes, keypoints, visibility, class_labels = (
                    file_helpers.open_yolo_keypoint_detection_label(
                        label_path=label_filepath,
                        num_keypoints=self.num_keypoints,
                        num_dims=self.num_dims,
                    )
                )
            else:
                # TODO (Thomas, 10/25): Log warning if label file does not exist.
                #   And keep track of how many files are missing labels.
                if self.skip_if_label_file_missing:
                    continue
                bboxes, keypoints, visibility, class_labels = [], [], [], []

            # Drop instances of excluded classes.
            keep = [label in class_id_to_internal_class_id for label in class_labels]
            bboxes, class_labels, keypoints, visibility = _filter_instances(
                keep=keep,
                bboxes=bboxes,
                class_labels=class_labels,
                keypoints=keypoints,
                visibility=visibility,
            )

            num_instances = len(bboxes)
            bboxes, class_labels, keypoints, visibility = _drop_instances_without_bbox(
                bboxes=bboxes,
                class_labels=class_labels,
                keypoints=keypoints,
                visibility=visibility,
            )
            num_dropped += num_instances - len(bboxes)

            # Map class IDs to internal class IDs.
            class_labels = [
                class_id_to_internal_class_id[label] for label in class_labels
            ]

            yield _image_info(
                image_path=image_filepath,
                bboxes=bboxes,
                class_labels=class_labels,
                keypoints=keypoints,
                visibility=visibility,
                areas=[
                    keypoint_helpers.resolve_area(area=None, bbox=bbox)
                    for bbox in bboxes
                ],
                num_keypoints=self.num_keypoints,
            )
        _warn_dropped_instances(num_dropped=num_dropped, location=self.label_dir)

    @staticmethod
    def get_dataset_cls() -> type[KeypointDetectionDataset]:
        return KeypointDetectionDataset


class COCOSplitArgs(PydanticConfig):
    annotations: PathLike
    images: PathLike | None = None


class COCOKeypointDetectionDataArgs(TaskDataArgs):
    """Data arguments for a COCO-format keypoint detection dataset.

    Labels are COCO JSON annotation files. Images resolve relative to the annotation
    file's parent directory, optionally under ``images``.

    The number of keypoints comes from the train annotations' ``categories``.
    """

    format: Literal["coco"] = "coco"
    train: COCOSplitArgs
    val: COCOSplitArgs
    ignore_classes: set[int] | None = Field(default=None, strict=False)
    skip_if_annotations_missing: bool = False
    include_crowd: bool = False
    flip_idx: list[int] | None = None
    """Optional keypoint mapping for horizontal flips.

    ``flip_idx[i]`` is the index keypoint ``i`` takes after a flip. Horizontal flips are
    disabled when this is omitted.
    """
    kpt_oks_sigmas: list[float] | None = Field(default=None, strict=False)
    """Optional per-keypoint tolerance for the OKS metric and loss.

    Larger is more forgiving. One positive value per keypoint. Defaults to the COCO
    values for 17 keypoints and to ``1 / num_keypoints`` otherwise.
    """

    @property
    def oks_sigmas(self) -> list[float]:
        """Returns the OKS tolerance per keypoint."""
        return keypoint_helpers.resolve_oks_sigmas(
            self.kpt_oks_sigmas, num_keypoints=self.num_keypoints
        )

    def resolve_data_paths(self, base_dir: Path) -> None:
        self.train.annotations = data_helpers.resolve_path(
            self.train.annotations, base_dir=base_dir
        )
        self.val.annotations = data_helpers.resolve_path(
            self.val.annotations, base_dir=base_dir
        )
        if self.train.images is not None:
            train_images = Path(self.train.images)
            self.train.images = (
                train_images.resolve() if train_images.is_absolute() else train_images
            )
        if self.val.images is not None:
            val_images = Path(self.val.images)
            self.val.images = (
                val_images.resolve() if val_images.is_absolute() else val_images
            )

    @functools.cached_property
    def _categories(self) -> list[dict[str, Any]]:
        """Reads and caches the categories from the train labels file.

        Always the training labels, so train and val share the class-to-internal-id
        mapping and the keypoint set. Cached so the file is read once for both.
        """
        with open(self.train.annotations) as f:
            categories = json.load(f).get("categories", [])
        return [dict(category) for category in categories]

    @functools.cached_property
    def _classes(self) -> dict[int, str]:
        return {category["id"]: category["name"] for category in self._categories}

    @functools.cached_property
    def num_keypoints(self) -> int:
        """Returns the number of keypoints in the included categories."""
        num_keypoints = keypoint_helpers.get_coco_num_keypoints(
            categories=self._categories,
            included_class_ids=self.included_classes.keys(),
        )
        # Not validated earlier because the annotation path can be unresolved.
        keypoint_helpers.validate_flip_idx(self.flip_idx, num_keypoints)
        keypoint_helpers.validate_kpt_oks_sigmas(self.kpt_oks_sigmas, num_keypoints)
        return num_keypoints

    def train_data_mmap_hash(self) -> str:
        return self._data_mmap_hash(split=self.train)

    def val_data_mmap_hash(self) -> str:
        return self._data_mmap_hash(split=self.val)

    def _data_mmap_hash(self, split: COCOSplitArgs) -> str:
        annotations_path = Path(split.annotations).resolve()
        images_dir = file_helpers.resolve_coco_images_dir(
            annotations_path, split.images
        )
        return str(
            (
                annotations_path,
                annotations_path.stat().st_mtime,
                images_dir,
                self.num_keypoints,
                sorted(self.ignore_classes) if self.ignore_classes else None,
                self.skip_if_annotations_missing,
                self.include_crowd,
            )
        )

    def _get_args(self, split: COCOSplitArgs) -> COCOKeypointDetectionDatasetArgs:
        return COCOKeypointDetectionDatasetArgs(
            labels=Path(split.annotations),
            data_dir=Path(split.images) if split.images is not None else None,
            classes=self._classes,
            num_keypoints=self.num_keypoints,
            ignore_classes=self.ignore_classes,
            skip_if_annotations_missing=self.skip_if_annotations_missing,
            include_crowd=self.include_crowd,
        )

    def get_train_args(self) -> COCOKeypointDetectionDatasetArgs:
        """Returns dataset args for the training split."""
        return self._get_args(split=self.train)

    def get_val_args(self) -> COCOKeypointDetectionDatasetArgs:
        """Returns dataset args for the validation split."""
        return self._get_args(split=self.val)

    @property
    def included_classes(self) -> dict[int, str]:
        """Returns included classes."""
        ignore_classes = set() if self.ignore_classes is None else self.ignore_classes
        return {
            class_id: class_name
            for class_id, class_name in self._classes.items()
            if class_id not in ignore_classes
        }

    @property
    def num_included_classes(self) -> int:
        return len(self.included_classes)


class COCOKeypointDetectionDatasetArgs(TaskDatasetArgs):
    """Dataset arguments for a single split of a COCO keypoint detection dataset."""

    labels: Path
    data_dir: Path | None
    classes: dict[int, str]
    num_keypoints: int
    ignore_classes: set[int] | None
    skip_if_annotations_missing: bool
    include_crowd: bool

    def list_image_info(self) -> Iterable[dict[str, str]]:
        """Yields image info dicts for each image in the COCO annotation file.

        - Coordinates are converted from COCO pixels to normalized [0, 1].
        - Bboxes go from (x, y, width, height) to (x_center, y_center, width, height).
        - Keypoints are not clipped: one annotated outside the frame keeps its
          position, so transforms can decide what to do with it.
        - Keypoints with visibility 0 sit at (0, 0) and must not be read.
        - Areas are relative to the image area. Missing areas are estimated from the
          bbox.
        - Instances with a missing or degenerate bbox get one derived from their
          labeled keypoints. Instances with neither are dropped.
        - Images without annotations are kept unless ``skip_if_annotations_missing``.
        """
        class_id_to_internal_class_id = (
            label_helpers.get_class_id_to_internal_class_id_mapping(
                class_ids=self.classes.keys(),
                ignore_classes=self.ignore_classes,
            )
        )
        with open(self.labels) as f:
            labels_dict = json.load(f)

        annotations_by_image_id: defaultdict[int, list[dict[str, Any]]] = defaultdict(
            list
        )
        for annotation in labels_dict.get("annotations", []):
            annotations_by_image_id[annotation["image_id"]].append(annotation)

        image_dir = file_helpers.resolve_coco_images_dir(self.labels, self.data_dir)

        num_dropped = 0
        for image in labels_dict["images"]:
            image_width_pixel = image["width"]
            image_height_pixel = image["height"]
            image_id = image["id"]
            image_filepath = image_dir / image["file_name"]

            bboxes: list[list[float]] = []
            class_labels: list[int] = []
            keypoints: list[list[list[float]]] = []
            visibility: list[list[int]] = []
            areas: list[float] = []

            if image_id in annotations_by_image_id:
                for annotation in annotations_by_image_id[image_id]:
                    category_id = annotation["category_id"]
                    if category_id not in class_id_to_internal_class_id:
                        continue
                    if annotation.get("iscrowd", 0) and not self.include_crowd:
                        continue

                    bbox, instance_keypoints, instance_visibility = (
                        file_helpers.parse_coco_keypoint_annotation(
                            annotation=annotation,
                            num_keypoints=self.num_keypoints,
                            image_width_pixel=image_width_pixel,
                            image_height_pixel=image_height_pixel,
                            labels_path=self.labels,
                        )
                    )
                    if bbox is None:
                        num_dropped += 1
                        continue

                    bboxes.append(bbox)
                    class_labels.append(class_id_to_internal_class_id[category_id])
                    keypoints.append(instance_keypoints)
                    visibility.append(instance_visibility)
                    area_pixel = annotation.get("area") or 0.0
                    areas.append(
                        keypoint_helpers.resolve_area(
                            area=area_pixel / (image_width_pixel * image_height_pixel),
                            bbox=bbox,
                        )
                    )
            else:
                # TODO (Simon, 04/26): Log warning if annotations do not exist for an
                #   image. And keep track of how many images are missing annotations.
                if self.skip_if_annotations_missing:
                    continue

            yield _image_info(
                image_path=image_filepath,
                bboxes=bboxes,
                class_labels=class_labels,
                keypoints=keypoints,
                visibility=visibility,
                areas=areas,
                num_keypoints=self.num_keypoints,
            )
        _warn_dropped_instances(num_dropped=num_dropped, location=self.labels)

    @staticmethod
    def get_dataset_cls() -> type[KeypointDetectionDataset]:
        return KeypointDetectionDataset


def _filter_instances(
    keep: list[bool],
    bboxes: list[list[float]],
    class_labels: list[int],
    keypoints: list[list[list[float]]],
    visibility: list[list[int]],
) -> tuple[list[list[float]], list[int], list[list[list[float]]], list[list[int]]]:
    """Applies the same mask to all four per-instance lists.

    They must stay in lockstep. A misalignment here only surfaces during training.
    """
    return (
        list(itertools.compress(bboxes, keep)),
        list(itertools.compress(class_labels, keep)),
        list(itertools.compress(keypoints, keep)),
        list(itertools.compress(visibility, keep)),
    )


def _drop_instances_without_bbox(
    bboxes: list[list[float]],
    class_labels: list[int],
    keypoints: list[list[list[float]]],
    visibility: list[list[int]],
) -> tuple[list[list[float]], list[int], list[list[list[float]]], list[list[int]]]:
    """Derives a box from the labeled keypoints where the box has no area.

    Drops instances left without a box.
    """
    kept_bboxes: list[list[float]] = []
    kept_class_labels: list[int] = []
    kept_keypoints: list[list[list[float]]] = []
    kept_visibility: list[list[int]] = []
    for bbox, class_label, instance_keypoints, instance_visibility in zip(
        bboxes, class_labels, keypoints, visibility
    ):
        resolved = keypoint_helpers.resolve_bbox(
            bbox=bbox, keypoints_xy=instance_keypoints, visibility=instance_visibility
        )
        if resolved is None:
            continue
        kept_bboxes.append(resolved)
        kept_class_labels.append(class_label)
        kept_keypoints.append(instance_keypoints)
        kept_visibility.append(instance_visibility)
    return kept_bboxes, kept_class_labels, kept_keypoints, kept_visibility


def _warn_dropped_instances(num_dropped: int, location: Path) -> None:
    if num_dropped > 0:
        logger.warning(
            f"Dropped {num_dropped} instances in '{location}' without a bbox with "
            "an area. Their bbox and labeled keypoints have zero width or height."
        )


def _image_info(
    image_path: Path,
    bboxes: list[list[float]],
    class_labels: list[int],
    keypoints: list[list[list[float]]],
    visibility: list[list[int]],
    areas: list[float],
    num_keypoints: int,
) -> dict[str, str]:
    """Serializes one image's labels into the flat string columns of the mmap."""
    assert len(bboxes) == len(class_labels) == len(keypoints) == len(visibility)
    assert len(areas) == len(bboxes)
    assert all(len(instance) == num_keypoints for instance in keypoints)
    assert all(len(instance) == num_keypoints for instance in visibility)
    return {
        "image_path": str(image_path),
        "bboxes": json.dumps(bboxes),
        "class_labels": json.dumps(class_labels),
        "keypoints": json.dumps(keypoints),
        "keypoint_visibility": json.dumps(visibility),
        "areas": json.dumps(areas),
    }
