#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any, Literal

from albumentations import BboxParams
from pydantic import Field

from lightly_train._task_models.ltdetr_components.ltdetr_schedule import (
    resolve_ltdetr_step_schedule,
)
from lightly_train._task_models.ltdetr_instance_segmentation.schedule import (
    resolve_no_aug_steps,
)
from lightly_train._transforms.albumentations_helpers import (
    ALBUMENTATIONS_GEQ_1_4_5,
    ALBUMENTATIONS_GEQ_2_0_1,
)
from lightly_train._transforms.ltdetr_transforms.keypoint_detection import (
    LTDETRKeypointDetectionTransform,
    LTDETRKeypointDetectionTransformArgs,
)
from lightly_train._transforms.ltdetr_transforms.utils import (
    resolve_image_size_for_patch_size,
    resolve_ltdetr_step_schedule_for_augmentation,
)
from lightly_train._transforms.transform import (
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
)
from lightly_train.types import ImageSizeTuple

logger = logging.getLogger(__name__)


class LTDETRKeypointDetectionRandomPhotometricDistortArgs(RandomPhotometricDistortArgs):
    prob: float = 0.5
    brightness: tuple[float, float] = (0.6, 1.4)
    contrast: tuple[float, float] = (0.6, 1.4)
    saturation: tuple[float, float] = (0.6, 1.4)
    hue: tuple[float, float] = (-0.4, 0.4)
    # ECPose doesn't shuffle the channels.
    channel_shuffle: bool = False


class LTDETRKeypointDetectionRandomZoomOutArgs(RandomZoomOutArgs):
    prob: float = 0.5
    fill: float = 0.0
    side_range: tuple[float, float] = (1.0, 4.0)
    step_start: int | Literal["auto"] = "auto"
    step_stop: int | Literal["auto"] | None = "auto"


class LTDETRKeypointDetectionRandomIoUCropArgs(RandomIoUCropArgs):
    prob: float = 0.8
    min_scale: float = 0.3
    max_scale: float = 1.0
    min_aspect_ratio: float = 0.5
    max_aspect_ratio: float = 2.0
    sampler_options: Sequence[float] | None = None
    crop_trials: int = 40
    iou_trials: int = 1000
    step_start: int | Literal["auto"] = "auto"
    step_stop: int | Literal["auto"] | None = "auto"


class LTDETRKeypointDetectionRandomFlipArgs(RandomFlipArgs):
    horizontal_prob: float = 0.5
    vertical_prob: float = 0.0


class LTDETRKeypointDetectionMosaicArgs(MosaicArgs):
    prob: float = 0.5
    output_size: int | Literal["auto"] = "auto"
    max_size: int | None = None
    rotation_range: float = 0.0
    translation_range: tuple[float, float] = (0.0, 0.0)
    scaling_range: tuple[float, float] = (1.0, 1.0)
    fill_value: int | float = 0
    max_cached_images: int = 50
    random_pop: bool = True
    step_start: int | Literal["auto"] = "auto"
    # "auto" stops halfway through the steps with strong augmentations.
    step_stop: int | Literal["auto"] | None = "auto"


class LTDETRKeypointDetectionMixUpArgs(MixUpArgs):
    # ECPose applies its mixup probability of 0.5 twice.
    prob: float = 0.25
    step_start: int | Literal["auto"] = "auto"
    step_stop: int | Literal["auto"] | None = "auto"


class LTDETRKeypointDetectionCopyBlendArgs(CopyBlendArgs):
    # Only applied to batches without mixup. Results in 25% mixup, 50% copyblend, and
    # 25% unchanged batches.
    prob: float = 2 / 3
    area_threshold: int = 100
    num_objects: int = 3
    expand_ratios: tuple[float, float] = (0.0, 0.0)
    step_start: int | Literal["auto"] = "auto"
    step_stop: int | Literal["auto"] | None = "auto"


class LTDETRKeypointDetectionResizeArgs(ResizeArgs):
    height: int | Literal["auto"] = "auto"
    width: int | Literal["auto"] = "auto"


class LTDETRKeypointDetectionTrainTransformArgs(LTDETRKeypointDetectionTransformArgs):
    channel_drop: None = None
    num_channels: int | Literal["auto"] = "auto"
    photometric_distort: LTDETRKeypointDetectionRandomPhotometricDistortArgs | None = (
        Field(default_factory=LTDETRKeypointDetectionRandomPhotometricDistortArgs)
    )
    random_zoom_out: LTDETRKeypointDetectionRandomZoomOutArgs | None = Field(
        default_factory=LTDETRKeypointDetectionRandomZoomOutArgs
    )
    # Disabled by default because ECPose doesn't use it.
    random_iou_crop: LTDETRKeypointDetectionRandomIoUCropArgs | None = None
    random_flip: LTDETRKeypointDetectionRandomFlipArgs | None = Field(
        default_factory=LTDETRKeypointDetectionRandomFlipArgs
    )
    flip_idx: list[int] | None = None
    random_rotate_90: RandomRotate90Args | None = None
    random_rotate: RandomRotationArgs | None = None
    image_size: ImageSizeTuple | Literal["auto"] = "auto"
    resize: ResizeArgs | None = Field(default_factory=LTDETRKeypointDetectionResizeArgs)
    scale_jitter: None = None
    mosaic: LTDETRKeypointDetectionMosaicArgs | None = Field(
        default_factory=LTDETRKeypointDetectionMosaicArgs
    )
    mixup: LTDETRKeypointDetectionMixUpArgs | None = Field(
        default_factory=LTDETRKeypointDetectionMixUpArgs
    )
    copyblend: LTDETRKeypointDetectionCopyBlendArgs | None = Field(
        default_factory=LTDETRKeypointDetectionCopyBlendArgs
    )
    bbox_params: BboxParams = Field(default_factory=lambda: _bbox_params(min_area=1.0))
    normalize: NormalizeArgs | Literal["auto"] | None = "auto"
    min_bbox_size_px: float = 4.0

    def resolve_auto(self, model_init_args: dict[str, Any]) -> None:
        _resolve_auto(self, model_init_args=model_init_args)

    def resolve_step_schedule(
        self,
        total_steps: int,
        num_batches_per_epoch_per_device: int,
        gradient_accumulation_steps: int,
    ) -> None:
        step_start = resolve_ltdetr_step_schedule(
            total_steps=total_steps,
            num_batches_per_epoch_per_device=num_batches_per_epoch_per_device,
            gradient_accumulation_steps=gradient_accumulation_steps,
        ).step_start
        step_stop = total_steps - resolve_no_aug_steps(
            total_steps=total_steps,
            num_batches_per_epoch_per_device=num_batches_per_epoch_per_device,
            gradient_accumulation_steps=gradient_accumulation_steps,
        )
        resolve_ltdetr_step_schedule_for_augmentation(
            args=self,
            total_steps=total_steps,
            num_batches_per_epoch_per_device=num_batches_per_epoch_per_device,
            gradient_accumulation_steps=gradient_accumulation_steps,
            mosaic_step_stop=step_start + (step_stop - step_start) // 2,
            # Unlike in object detection, mixup does not stop together with mosaic.
            mixup_step_stop=step_stop,
            strong_aug_step_stop=step_stop,
        )

    def resolve_incompatible(self) -> None:
        if self.random_flip is not None and self.flip_idx is None:
            logger.warning(
                "Disabling random flips because the dataset does not define "
                "'flip_idx'. Set 'flip_idx' in the data config to enable them."
            )
            self.random_flip = None


class LTDETRKeypointDetectionValTransformArgs(LTDETRKeypointDetectionTransformArgs):
    channel_drop: None = None
    num_channels: int | Literal["auto"] = "auto"
    photometric_distort: None = None
    random_zoom_out: None = None
    random_iou_crop: None = None
    random_flip: None = None
    flip_idx: None = None
    random_rotate_90: None = None
    random_rotate: None = None
    image_size: ImageSizeTuple | Literal["auto"] = "auto"
    resize: ResizeArgs | None = Field(default_factory=LTDETRKeypointDetectionResizeArgs)
    scale_jitter: None = None
    mosaic: None = None
    mixup: None = None
    copyblend: None = None
    bbox_params: BboxParams = Field(default_factory=lambda: _bbox_params(min_area=0.0))
    normalize: NormalizeArgs | Literal["auto"] | None = "auto"
    min_bbox_size_px: float = 0.0

    def resolve_auto(self, model_init_args: dict[str, Any]) -> None:
        _resolve_auto(self, model_init_args=model_init_args)


class LTDETRKeypointDetectionTrainTransform(LTDETRKeypointDetectionTransform):
    transform_args_cls = LTDETRKeypointDetectionTrainTransformArgs


class LTDETRKeypointDetectionValTransform(LTDETRKeypointDetectionTransform):
    transform_args_cls = LTDETRKeypointDetectionValTransformArgs


def _bbox_params(min_area: float) -> BboxParams:
    return BboxParams(
        format="yolo",
        label_fields=["class_labels", "indices"],
        min_area=min_area,
        min_width=0.0,
        min_height=0.0,
        **(dict(filter_invalid_bboxes=True) if ALBUMENTATIONS_GEQ_2_0_1 else {}),
        **(dict(clip=True) if ALBUMENTATIONS_GEQ_1_4_5 else {}),
    )


def _resolve_auto(
    args: LTDETRKeypointDetectionTrainTransformArgs
    | LTDETRKeypointDetectionValTransformArgs,
    model_init_args: dict[str, Any],
) -> None:
    if args.image_size == "auto":
        args.image_size = resolve_image_size_for_patch_size(
            model_init_args,
            default_image_size=(640, 640),
            patch_size=model_init_args.get("patch_size"),
        )
    height, width = args.image_size
    if args.resize is not None:
        args.resize.resolve_auto(height=height, width=width)
    if args.mosaic is not None:
        args.mosaic.resolve_auto(height=height, width=width)

    if args.normalize == "auto":
        normalize = model_init_args.get("image_normalize", "none")
        if normalize is None:
            args.normalize = None
        elif normalize == "none":
            args.normalize = NormalizeArgs()
        else:
            args.normalize = NormalizeArgs.from_dict(normalize)

    if args.num_channels == "auto":
        args.num_channels = 3 if args.normalize is None else len(args.normalize.mean)
    if args.num_channels != 3:
        raise ValueError(
            "LT-DETR keypoint detection only supports RGB images but num_channels is "
            f"{args.num_channels}."
        )
