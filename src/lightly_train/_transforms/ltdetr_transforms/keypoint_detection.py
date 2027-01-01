#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
import torch
from albumentations import (
    BasicTransform,
    BboxParams,
    Compose,
    DualTransform,
    HorizontalFlip,
    KeypointParams,
    RandomRotate90,
    Rotate,
    VerticalFlip,
)
from numpy.typing import NDArray
from pydantic import ConfigDict, field_validator
from torch import Tensor

from lightly_train._data import keypoint_helpers
from lightly_train._transforms.copyblend import CopyBlend
from lightly_train._transforms.keypoint_labels import KeypointLabels
from lightly_train._transforms.ltdetr_transforms.components import (
    StepActivationTracker,
    StepScheduledCompose,
)
from lightly_train._transforms.ltdetr_transforms.utils import (
    filter_degenerate_yolo_boxes,
    filter_normalized_cxcywh_min_size,
    is_step_start_or_stop_configured,
    normalize_bboxes_and_labels,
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
    ActivationPolicyArgs,
    ChannelDropArgs,
    CopyBlendArgs,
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
    ScaleJitterArgs,
)
from lightly_train.types import (
    ImageSizeTuple,
    KeypointDetectionBatch,
    KeypointDetectionDatasetItem,
    NDArrayAreas,
    NDArrayBBoxes,
    NDArrayClasses,
    NDArrayImage,
    NDArrayKeypoints,
    NDArrayKeypointVisibility,
)


class LTDETRKeypointDetectionTransformInput(TaskTransformInput):
    image: NDArrayImage
    bboxes: NDArrayBBoxes
    class_labels: NDArrayClasses
    keypoints: NDArrayKeypoints
    keypoint_visibility: NDArrayKeypointVisibility
    areas: NDArrayAreas


class LTDETRKeypointDetectionTransformOutput(TaskTransformOutput):
    image: NDArrayImage
    bboxes: NDArrayBBoxes
    class_labels: NDArrayClasses
    keypoints: NDArrayKeypoints
    keypoint_visibility: NDArrayKeypointVisibility
    areas: NDArrayAreas


class LTDETRKeypointDetectionTransformArgs(TaskTransformArgs):
    """Transform arguments for LT-DETR keypoint detection.

    Task-specific transforms subclass this to set their own field defaults; it is
    not used directly.
    """

    channel_drop: ChannelDropArgs | None
    num_channels: int | Literal["auto"]
    photometric_distort: RandomPhotometricDistortArgs | None
    random_zoom_out: RandomZoomOutArgs | None
    random_iou_crop: RandomIoUCropArgs | None
    random_flip: RandomFlipArgs | None
    flip_idx: list[int] | None = None
    """Index of each keypoint after mirroring the image. Required for flips."""
    random_rotate_90: RandomRotate90Args | None
    random_rotate: RandomRotationArgs | None
    image_size: ImageSizeTuple | Literal["auto"]
    mixup: MixUpArgs | None = None
    copyblend: CopyBlendArgs | None = None
    mosaic: MosaicArgs | None = None
    scale_jitter: ScaleJitterArgs | None = None
    resize: ResizeArgs | None
    bbox_params: BboxParams | None
    normalize: NormalizeArgs | Literal["auto"] | None
    min_bbox_size_px: float = 0.0

    # Necessary for BboxParams, which are not serializable by pydantic.
    model_config = ConfigDict(arbitrary_types_allowed=True)

    @field_validator("flip_idx")
    @classmethod
    def validate_flip_idx(cls, v: list[int] | None) -> list[int] | None:
        if v is not None:
            keypoint_helpers.validate_flip_idx(v, num_keypoints=len(v))
        return v


class LTDETRKeypointDetectionTransform(TaskTransform):
    transform_args_cls: type[LTDETRKeypointDetectionTransformArgs] = (
        LTDETRKeypointDetectionTransformArgs
    )

    def __init__(self, transform_args: LTDETRKeypointDetectionTransformArgs) -> None:
        super().__init__(transform_args=transform_args)
        self.transform_args: LTDETRKeypointDetectionTransformArgs = transform_args
        if transform_args.random_flip is not None and transform_args.flip_idx is None:
            raise ValueError("Random flips require 'flip_idx' to be set.")
        self._transform_compose = _KeypointAwareStepScheduledCompose(transform_args)

    def set_step(self, step: int) -> None:
        self._transform_compose.set_step(step)

    def uses_step_dependent_worker_state(self) -> bool:
        return self._transform_compose.uses_step_dependent_worker_state()

    def requires_dataloader_reinitialization(self) -> bool:
        return self._transform_compose.requires_dataloader_reinitialization()

    def mark_dataloader_as_reinitialized(self) -> None:
        self._transform_compose.mark_dataloader_as_reinitialized()

    def __call__(
        self, input: LTDETRKeypointDetectionTransformInput
    ) -> LTDETRKeypointDetectionTransformOutput:
        image = input["image"]
        keypoint_helpers.validate_flip_idx(
            self.transform_args.flip_idx, num_keypoints=input["keypoints"].shape[1]
        )
        # Not all albumentations versions clip boxes. Clipping here also makes the area
        # ratios relative to the visible part of the boxes.
        bboxes, class_labels, indices = filter_degenerate_yolo_boxes(
            bboxes=_clip_bboxes(input["bboxes"]),
            class_labels=input["class_labels"],
            indices=np.arange(len(input["bboxes"]), dtype=np.int64),
        )
        assert indices is not None
        labels = KeypointLabels(
            keypoints=input["keypoints"][indices],
            visibility=input["keypoint_visibility"][indices],
            area_ratios=input["areas"][indices] / _bbox_areas(bboxes),
        )

        apply_mosaic = self._transform_compose.should_apply_mosaic()
        if apply_mosaic:
            image, bboxes, class_labels, _, mosaic_labels = (
                self._transform_compose.mosaic(  # type: ignore[misc]
                    image, bboxes, class_labels, keypoint_labels=labels
                )
            )
            assert mosaic_labels is not None
            bboxes, class_labels, indices = filter_degenerate_yolo_boxes(
                bboxes=bboxes,
                class_labels=class_labels,
                indices=np.arange(len(bboxes), dtype=np.int64),
            )
            assert indices is not None
            labels = mosaic_labels.select(indices)

        transform = self._transform_compose.get_transform(
            skip_zoomout_ioucrop=apply_mosaic
        )
        height, width = image.shape[:2]
        bbox_sizes = bboxes[:, 2:] * [width, height]
        transformed = transform(
            image=image,
            bboxes=bboxes,
            class_labels=class_labels,
            indices=np.arange(len(bboxes), dtype=np.int64),
            keypoints=np.concatenate(
                [
                    _REFERENCE_POINTS,
                    (labels.keypoints * [width, height]).reshape(-1, 2),
                ]
            ),
        )

        # Some albumentations versions return lists instead of arrays.
        image = transformed["image"]
        bboxes, class_labels = normalize_bboxes_and_labels(
            transformed["bboxes"], transformed["class_labels"]
        )
        bboxes = bboxes.reshape(-1, 4).astype(np.float64)
        indices = np.array(transformed["indices"], dtype=np.int64)
        points = np.array(
            [point[:2] for point in transformed["keypoints"]], dtype=np.float64
        )

        height, width = image.shape[:2]
        num_reference_points = len(_REFERENCE_POINTS)
        keypoints = points[num_reference_points:].reshape(labels.keypoints.shape)
        # Areas are approximate if a box is cropped before it is rotated.
        matrix = _get_transform_matrix(points[:num_reference_points])
        labels = (
            labels.move(keypoints / [width, height])
            .correct_area_ratios(bbox_sizes=bbox_sizes, matrix=matrix)
            .select(indices)
        )
        if self.transform_args.random_iou_crop is not None:
            # Crops can move keypoints annotated outside of the image far away.
            labels = labels.unlabel_outside()
        if np.linalg.det(matrix) < 0:  # Mirrored
            assert self.transform_args.flip_idx is not None
            flip_idx = self.transform_args.flip_idx
            labels = KeypointLabels(
                keypoints=labels.keypoints[:, flip_idx],
                visibility=labels.visibility[:, flip_idx],
                area_ratios=labels.area_ratios,
            )

        return {
            "image": image,
            "bboxes": bboxes,
            "class_labels": class_labels.astype(np.int64),
            "keypoints": labels.keypoints,
            "keypoint_visibility": labels.visibility,
            "areas": labels.area_ratios * _bbox_areas(bboxes),
        }


class LTDETRKeypointDetectionCollateFunction(TaskCollateFunction):
    def __init__(
        self,
        split: Literal["train", "val"],
        transform_args: LTDETRKeypointDetectionTransformArgs,
    ) -> None:
        super().__init__(split, transform_args)
        self.transform_args: LTDETRKeypointDetectionTransformArgs = transform_args
        self.mixup = MixUp()
        self.copyblend: CopyBlend | None = None
        if transform_args.copyblend is not None:
            self.copyblend = CopyBlend(
                area_threshold=transform_args.copyblend.area_threshold,
                num_objects=transform_args.copyblend.num_objects,
                expand_ratios=transform_args.copyblend.expand_ratios,
            )
        self._activation = StepActivationTracker(
            self._get_transform_active_status_at_step
        )

    def set_step(self, step: int) -> None:
        self._activation.set_step(step)

    def uses_step_dependent_worker_state(self) -> bool:
        return any(
            args is not None
            and args.prob > 0.0
            and is_step_start_or_stop_configured(args)
            for args in (self.transform_args.mixup, self.transform_args.copyblend)
        )

    def requires_dataloader_reinitialization(self) -> bool:
        return self._activation.requires_dataloader_reinitialization()

    def mark_dataloader_as_reinitialized(self) -> None:
        self._activation.mark_dataloader_as_reinitialized()

    def __call__(
        self, batch: list[KeypointDetectionDatasetItem]
    ) -> KeypointDetectionBatch:
        items = [_to_collate_item(item) for item in batch]
        if self.split == "train":
            items = [_drop_unlabeled_instances(item) for item in items]

        if len(items) >= 2 and self._should_apply(self.transform_args.mixup):
            items = self.mixup(items)
        elif self.copyblend is not None and self._should_apply(
            self.transform_args.copyblend
        ):
            items = self.copyblend(items)
            # Objects can be copied without any of their keypoints.
            items = [_drop_unlabeled_instances(item) for item in items]

        items = [
            _drop_small_instances(
                item, min_size_px=self.transform_args.min_bbox_size_px
            )
            for item in items
        ]

        labels: list[KeypointLabels] = [item["keypoint_labels"] for item in items]
        return {
            "image_path": [item["image_path"] for item in batch],
            "image": torch.stack(
                [torch.from_numpy(item["image"]).permute(2, 0, 1) for item in items]
            ).contiguous(),
            "bboxes": [_to_float_tensor(item["bboxes"]) for item in items],
            "classes": [torch.from_numpy(item["class_labels"]) for item in items],
            "keypoints": [_to_float_tensor(label.keypoints) for label in labels],
            "keypoint_visibility": [
                torch.from_numpy(label.visibility) for label in labels
            ],
            "areas": [
                _to_float_tensor(label.area_ratios * _bbox_areas(item["bboxes"]))
                for label, item in zip(labels, items)
            ],
            "original_size": [item["original_size"] for item in batch],
        }

    def _get_transform_active_status_at_step(self, step: int) -> tuple[bool, bool]:
        return (
            _is_active(self.transform_args.mixup, step=step),
            _is_active(self.transform_args.copyblend, step=step),
        )

    def _should_apply(self, args: MixUpArgs | CopyBlendArgs | None) -> bool:
        return (
            args is not None
            and _is_active(args, step=self._activation.step)
            and np.random.random() < args.prob
        )


class _KeypointAwareStepScheduledCompose(StepScheduledCompose):
    def _build_transform(self, key: tuple[bool, bool, bool]) -> Compose:
        return Compose(
            _align_keypoints_with_bboxes(super()._build_transform(key).transforms),
            bbox_params=self.transform_args.bbox_params,
            # Keep all keypoints to preserve the alignment with the instances.
            keypoint_params=KeypointParams(format="xy", remove_invisible=False),
        )


class _ShiftKeypoints(DualTransform):  # type: ignore[misc]
    """Shifts keypoints by a number of pixels. Images and boxes are unchanged."""

    def __init__(self, shift: float) -> None:
        super().__init__(p=1.0)
        self.shift = shift

    def apply(self, img: NDArrayImage, **params: Any) -> NDArrayImage:
        return img

    def apply_to_bboxes(self, bboxes: Any, *args: Any, **params: Any) -> Any:
        return bboxes

    def apply_to_keypoints(self, keypoints: Any, *args: Any, **params: Any) -> Any:
        if isinstance(keypoints, np.ndarray):
            keypoints = keypoints.copy()
            keypoints[:, :2] += self.shift
            return keypoints
        # Some albumentations versions use lists of tuples.
        return [(x + self.shift, y + self.shift, *rest) for x, y, *rest in keypoints]

    def get_transform_init_args_names(self) -> tuple[str, ...]:
        return ("shift",)


def _align_keypoints_with_bboxes(
    transforms: Sequence[BasicTransform],
) -> list[BasicTransform]:
    """Makes flips and rotations move keypoints in the same way as boxes.

    Albumentations flips and rotates keypoints as pixel indices, where 0 is the center
    of the first pixel. For boxes, 0 is the image border.
    """
    aligned: list[BasicTransform] = []
    for transform in transforms:
        if isinstance(
            transform, (HorizontalFlip, VerticalFlip, RandomRotate90, Rotate)
        ):
            aligned += [_ShiftKeypoints(-0.5), transform, _ShiftKeypoints(0.5)]
        else:
            aligned.append(transform)
    return aligned


# Origin and one point on each axis, in pixels. Transformed together with the keypoints to
# recover the transform matrix.
_REFERENCE_LENGTH = 100.0
_REFERENCE_POINTS: NDArray[np.float64] = np.array(
    [[0.0, 0.0], [_REFERENCE_LENGTH, 0.0], [0.0, _REFERENCE_LENGTH]]
)


def _get_transform_matrix(
    reference_points: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Returns the (2, 2) matrix that moved the reference points, without translation."""
    origin, x_point, y_point = reference_points
    matrix: NDArray[np.float64] = (
        np.stack([x_point - origin, y_point - origin], axis=1) / _REFERENCE_LENGTH
    )
    return matrix


def _clip_bboxes(bboxes: NDArrayBBoxes) -> NDArrayBBoxes:
    """Clips normalized (x_center, y_center, width, height) boxes to the image."""
    mins = np.clip(bboxes[:, :2] - bboxes[:, 2:] / 2, 0.0, 1.0)
    maxs = np.clip(bboxes[:, :2] + bboxes[:, 2:] / 2, 0.0, 1.0)
    sizes = maxs - mins
    # Boxes that only touch the image can have a tiny size because of rounding.
    sizes[sizes < 1e-6] = 0.0
    return np.concatenate([(mins + maxs) / 2, sizes], axis=1)


def _is_active(args: ActivationPolicyArgs | None, step: int) -> bool:
    return args is not None and args.is_active(step)


def _bbox_areas(bboxes: NDArrayBBoxes) -> NDArrayAreas:
    areas: NDArrayAreas = bboxes[:, 2] * bboxes[:, 3]
    return areas


def _to_collate_item(item: KeypointDetectionDatasetItem) -> dict[str, Any]:
    return {
        "image": item["image"],
        "bboxes": item["bboxes"],
        "class_labels": item["classes"],
        "keypoint_labels": KeypointLabels(
            keypoints=item["keypoints"],
            visibility=item["keypoint_visibility"],
            area_ratios=item["areas"] / _bbox_areas(item["bboxes"]),
        ),
    }


def _drop_unlabeled_instances(item: dict[str, Any]) -> dict[str, Any]:
    labels: KeypointLabels = item["keypoint_labels"]
    return _select_instances(item, keep=labels.is_labeled())


def _drop_small_instances(item: dict[str, Any], min_size_px: float) -> dict[str, Any]:
    height, width = item["image"].shape[:2]
    keep = filter_normalized_cxcywh_min_size(
        torch.from_numpy(item["bboxes"]),
        image_size=(height, width),
        min_size_px=min_size_px,
    )
    return _select_instances(item, keep=keep.numpy())


def _select_instances(item: dict[str, Any], keep: NDArray[np.bool_]) -> dict[str, Any]:
    labels: KeypointLabels = item["keypoint_labels"]
    return {
        "image": item["image"],
        "bboxes": item["bboxes"][keep],
        "class_labels": item["class_labels"][keep],
        "keypoint_labels": labels.select(keep),
    }


def _to_float_tensor(array: NDArray[np.float64]) -> Tensor:
    return torch.from_numpy(array).float()
