#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

from typing import Any, ClassVar, Literal

import numpy as np
import torch
from albumentations import BboxParams
from numpy.typing import NDArray
from pydantic import ConfigDict

from lightly_train._data import yolo_helpers
from lightly_train._transforms.keypoint_labels import BoxCornerLabels, KeypointLabels
from lightly_train._transforms.ltdetr_transforms.components import (
    KeypointAwareStepScheduledCompose,
    StepActivationTracker,
)
from lightly_train._transforms.ltdetr_transforms.utils import (
    REFERENCE_POINTS,
    filter_degenerate_yolo_boxes,
    get_transform_matrix,
    is_step_start_or_stop_configured,
)
from lightly_train._transforms.mixup import MixUp
from lightly_train._transforms.task_transform import (
    TaskCollateFunction,
    TaskTransform,
    TaskTransformArgs,
    TaskTransformInput,
    TaskTransformOutput,
)
from lightly_train._transforms.transform import (
    ChannelDropArgs,
    MixUpArgs,
    MosaicArgs,
    NormalizeArgs,
    RandomFlipArgs,
    RandomIoUCropArgs,
    RandomPhotometricDistortArgs,
    RandomRotate90Args,
    RandomRotationArgs,
    RandomZoomOutArgs,
    ResizeArgs,
)
from lightly_train.types import (
    ImageSizeTuple,
    NDArrayBBoxes,
    NDArrayClasses,
    NDArrayImage,
    NDArrayKeypoints,
    NDArrayOBBoxes,
    OrientedObjectDetectionBatch,
    OrientedObjectDetectionDatasetItem,
)

# Smaller boxes are dropped during training. In pixels.
_MIN_BOX_SIZE = 1.0


class LTDETROrientedObjectDetectionTransformInput(TaskTransformInput):
    image: NDArrayImage
    corners: NDArrayKeypoints  # Normalized (x, y) with shape (n_boxes, 4, 2).
    class_labels: NDArrayClasses


class LTDETROrientedObjectDetectionTransformOutput(TaskTransformOutput):
    image: NDArrayImage
    bboxes: NDArrayOBBoxes  # See OrientedObjectDetectionDatasetItem.
    class_labels: NDArrayClasses


class LTDETROrientedObjectDetectionTransformArgs(TaskTransformArgs):
    """Transform arguments for LT-DETR oriented object detection.

    Task-specific transforms subclass this to set their own field defaults; it is
    not used directly.
    """

    channel_drop: ChannelDropArgs | None
    num_channels: int | Literal["auto"]
    photometric_distort: RandomPhotometricDistortArgs | None
    random_zoom_out: RandomZoomOutArgs | None
    random_iou_crop: RandomIoUCropArgs | None
    random_flip: RandomFlipArgs | None
    random_rotate_90: RandomRotate90Args | None
    random_rotate: RandomRotationArgs | None
    image_size: ImageSizeTuple | Literal["auto"]
    mixup: MixUpArgs | None = None
    copyblend: None = None
    mosaic: MosaicArgs | None = None
    scale_jitter: None = None
    resize: ResizeArgs | None
    bbox_params: BboxParams | None
    normalize: NormalizeArgs | Literal["auto"] | None

    # Necessary for BboxParams, which are not serializable by pydantic.
    model_config = ConfigDict(arbitrary_types_allowed=True)


class LTDETROrientedObjectDetectionTransform(TaskTransform):
    transform_args_cls: type[LTDETROrientedObjectDetectionTransformArgs] = (
        LTDETROrientedObjectDetectionTransformArgs
    )
    # Drop boxes that are empty or centered outside of the input image. Otherwise,
    # mosaic and zoom out can move them inside.
    drop_invalid_inputs: ClassVar[bool] = False

    def __init__(
        self, transform_args: LTDETROrientedObjectDetectionTransformArgs
    ) -> None:
        super().__init__(transform_args=transform_args)
        self.transform_args: LTDETROrientedObjectDetectionTransformArgs = transform_args
        self._transform_compose = KeypointAwareStepScheduledCompose(transform_args)

    def set_step(self, step: int) -> None:
        self._transform_compose.set_step(step)

    def uses_step_dependent_worker_state(self) -> bool:
        return self._transform_compose.uses_step_dependent_worker_state()

    def requires_dataloader_reinitialization(self) -> bool:
        return self._transform_compose.requires_dataloader_reinitialization()

    def mark_dataloader_as_reinitialized(self) -> None:
        self._transform_compose.mark_dataloader_as_reinitialized()

    def __call__(
        self, input: LTDETROrientedObjectDetectionTransformInput
    ) -> LTDETROrientedObjectDetectionTransformOutput:
        image = input["image"]
        labels: KeypointLabels = BoxCornerLabels.from_corners(input["corners"])
        class_labels = input["class_labels"]

        if self.drop_invalid_inputs:
            keep = _is_center_inside(labels.keypoints.mean(axis=1), size=(1.0, 1.0))
            keep &= np.all(_get_enclosing_bboxes(labels.keypoints)[:, 2:] > 0, axis=1)
            labels, class_labels = labels.select(keep), class_labels[keep]

        apply_mosaic = self._transform_compose.should_apply_mosaic()
        if apply_mosaic:
            image, _, class_labels, _, mosaic_labels = self._transform_compose.mosaic(  # type: ignore[misc]
                image,
                _get_enclosing_bboxes(labels.keypoints),
                class_labels,
                keypoint_labels=labels,
            )
            assert mosaic_labels is not None
            labels = mosaic_labels

        # Albumentations needs axis-aligned boxes inside of the image.
        bboxes, class_labels, indices = filter_degenerate_yolo_boxes(
            bboxes=_get_enclosing_bboxes(labels.keypoints),
            class_labels=class_labels,
            indices=np.arange(len(labels), dtype=np.int64),
        )
        assert indices is not None
        labels = labels.select(indices)

        transform = self._transform_compose.get_transform(
            skip_zoomout_ioucrop=apply_mosaic
        )
        height, width = image.shape[:2]
        # Albumentations places keypoints at pixel centers, but the edge of a box is
        # between pixels. Without the offset, flips move boxes by one pixel.
        corners = labels.keypoints * [width, height] - 0.5
        transformed = transform(
            image=image,
            bboxes=bboxes,
            class_labels=class_labels,
            indices=np.arange(len(bboxes), dtype=np.int64),
            keypoints=np.concatenate([REFERENCE_POINTS, corners.reshape(-1, 2)]),
        )

        # Some albumentations versions return lists instead of arrays.
        indices = np.array(transformed["indices"], dtype=np.int64)
        points = np.array(
            [point[:2] for point in transformed["keypoints"]], dtype=np.float64
        )
        matrix = get_transform_matrix(points[: len(REFERENCE_POINTS)])
        # The resize scales the offset.
        points += 0.5 * np.linalg.norm(matrix, axis=1)
        corners = points[len(REFERENCE_POINTS) :].reshape(-1, 8)[indices]
        return {
            "image": transformed["image"],
            "bboxes": yolo_helpers.oriented_bbox_from_corners(corners),
            "class_labels": np.array(transformed["class_labels"], dtype=np.int64),
        }


class LTDETROrientedObjectDetectionCollateFunction(TaskCollateFunction):
    def __init__(
        self,
        split: Literal["train", "val"],
        transform_args: LTDETROrientedObjectDetectionTransformArgs,
    ) -> None:
        super().__init__(split, transform_args)
        self.transform_args: LTDETROrientedObjectDetectionTransformArgs = transform_args
        self.mixup = MixUp()
        self._activation = StepActivationTracker(
            self._get_transform_active_status_at_step
        )

    def set_step(self, step: int) -> None:
        self._activation.set_step(step)

    def uses_step_dependent_worker_state(self) -> bool:
        mixup = self.transform_args.mixup
        return (
            mixup is not None
            and mixup.prob > 0.0
            and is_step_start_or_stop_configured(mixup)
        )

    def requires_dataloader_reinitialization(self) -> bool:
        return self._activation.requires_dataloader_reinitialization()

    def mark_dataloader_as_reinitialized(self) -> None:
        self._activation.mark_dataloader_as_reinitialized()

    def __call__(
        self, batch: list[OrientedObjectDetectionDatasetItem]
    ) -> OrientedObjectDetectionBatch:
        items: list[dict[str, Any]] = [
            {
                "image": item["image"],
                "bboxes": item["bboxes"],
                "class_labels": item["classes"],
            }
            for item in batch
        ]
        if self.split == "train":
            items = [_drop_invalid_boxes(item) for item in items]

        mixup = self.transform_args.mixup
        if (
            mixup is not None
            and len(items) >= 2
            and self._is_mixup_active(self._activation.step)
            and np.random.random() < mixup.prob
        ):
            items = self.mixup(items)

        return {
            "image_path": [item["image_path"] for item in batch],
            "image": torch.stack(
                [torch.from_numpy(item["image"]).permute(2, 0, 1) for item in items]
            ).contiguous(),
            "bboxes": [torch.from_numpy(item["bboxes"]).float() for item in items],
            "classes": [torch.from_numpy(item["class_labels"]) for item in items],
            "original_size": [item["original_size"] for item in batch],
        }

    def _get_transform_active_status_at_step(self, step: int) -> tuple[bool, ...]:
        return (self._is_mixup_active(step),)

    def _is_mixup_active(self, step: int) -> bool:
        mixup = self.transform_args.mixup
        return mixup is not None and mixup.is_active(step)


def _get_enclosing_bboxes(corners: NDArrayKeypoints) -> NDArrayBBoxes:
    """Returns normalized (x_center, y_center, width, height) boxes around the corners.

    The boxes are clipped to the image.
    """
    mins = np.clip(corners.min(axis=1), 0.0, 1.0)
    maxs = np.clip(corners.max(axis=1), 0.0, 1.0)
    sizes = maxs - mins
    # Boxes that only touch the image can have a tiny size because of rounding.
    sizes[sizes < 1e-6] = 0.0
    return np.concatenate([(mins + maxs) / 2, sizes], axis=1)


def _is_center_inside(
    centers: NDArray[np.float64], size: tuple[float, float]
) -> NDArray[np.bool_]:
    """Returns a mask of the (x, y) centers inside of an image with (width, height)."""
    is_inside: NDArray[np.bool_] = np.all((centers >= 0) & (centers <= size), axis=1)
    return is_inside


def _drop_invalid_boxes(item: dict[str, Any]) -> dict[str, Any]:
    """Drops boxes that are tiny or centered outside of the image.

    The remaining boxes are not cut at the border of the image.
    """
    height, width = item["image"].shape[:2]
    bboxes = item["bboxes"]
    keep = _is_center_inside(bboxes[:, :2], size=(width, height)) & np.all(
        bboxes[:, 2:4] >= _MIN_BOX_SIZE, axis=1
    )
    return {
        "image": item["image"],
        "bboxes": bboxes[keep],
        "class_labels": item["class_labels"][keep],
    }
