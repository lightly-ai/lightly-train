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

from albumentations import BboxParams
from pydantic import Field

from lightly_train._transforms.albumentations_helpers import (
    ALBUMENTATIONS_GEQ_1_4_5,
    ALBUMENTATIONS_GEQ_2_0_1,
)
from lightly_train._transforms.ltdetr_transforms.oriented_object_detection import (
    LTDETROrientedObjectDetectionTransform,
    LTDETROrientedObjectDetectionTransformArgs,
)
from lightly_train._transforms.ltdetr_transforms.utils import (
    resolve_image_size_for_patch_size,
    resolve_ltdetr_step_schedule_for_augmentation,
)
from lightly_train._transforms.transform import (
    FixedAspectRatioIoUCropArgs,
    MixUpArgs,
    MosaicArgs,
    NormalizeArgs,
    RandomFlipArgs,
    RandomPhotometricDistortArgs,
    RandomRotate90Args,
    RandomRotationArgs,
    RandomZoomOutArgs,
    ResizeArgs,
)
from lightly_train.types import ImageSizeTuple

# Expected by the DINOv3 backbones that are pretrained on satellite images.
_SAT493M_NORMALIZE: dict[str, tuple[float, ...]] = {
    "mean": (0.430, 0.411, 0.296),
    "std": (0.213, 0.156, 0.143),
}


class LTDETROrientedObjectDetectionRandomPhotometricDistortArgs(
    RandomPhotometricDistortArgs
):
    prob: float = 0.5
    brightness: tuple[float, float] = (0.875, 1.125)
    contrast: tuple[float, float] = (0.5, 1.5)
    saturation: tuple[float, float] = (0.5, 1.5)
    hue: tuple[float, float] = (-0.05, 0.05)
    step_start: int | Literal["auto"] = "auto"
    step_stop: int | Literal["auto"] | None = "auto"


class LTDETROrientedObjectDetectionRandomZoomOutArgs(RandomZoomOutArgs):
    prob: float = 0.5
    fill: float = 0.0
    side_range: tuple[float, float] = (1.0, 4.0)
    step_start: int | Literal["auto"] = "auto"
    step_stop: int | Literal["auto"] | None = "auto"


# The crop has the aspect ratio of the output. Otherwise, the resize shears rotated boxes.
class LTDETROrientedObjectDetectionRandomIoUCropArgs(FixedAspectRatioIoUCropArgs):
    prob: float = 0.8
    min_scale: float = 0.3
    max_scale: float = 1.0
    sampler_options: Sequence[float] | None = None
    crop_trials: int = 40
    iou_trials: int = 1000
    step_start: int | Literal["auto"] = "auto"
    step_stop: int | Literal["auto"] | None = "auto"


class LTDETROrientedObjectDetectionRandomFlipArgs(RandomFlipArgs):
    horizontal_prob: float = 0.5
    vertical_prob: float = 0.0


class LTDETROrientedObjectDetectionMosaicArgs(MosaicArgs):
    prob: float = 0.5
    # "auto" resolves to the longer side of the image size. Objects in aerial images are
    # too small for smaller tiles.
    output_size: int | Literal["auto"] = "auto"
    max_size: int | None = None
    rotation_range: float = 0.0
    translation_range: tuple[float, float] = (0.1, 0.1)
    scaling_range: tuple[float, float] = (0.5, 1.5)
    fill_value: int | float = 0
    max_cached_images: int = 50
    random_pop: bool = True
    step_start: int | Literal["auto"] = "auto"
    step_stop: int | Literal["auto"] | None = "auto"


class LTDETROrientedObjectDetectionMixUpArgs(MixUpArgs):
    prob: float = 0.5
    step_start: int | Literal["auto"] = "auto"
    step_stop: int | Literal["auto"] | None = "auto"


class LTDETROrientedObjectDetectionResizeArgs(ResizeArgs):
    height: int | Literal["auto"] = "auto"
    width: int | Literal["auto"] = "auto"


class LTDETROrientedObjectDetectionTrainTransformArgs(
    LTDETROrientedObjectDetectionTransformArgs
):
    channel_drop: None = None
    num_channels: int | Literal["auto"] = "auto"
    photometric_distort: (
        LTDETROrientedObjectDetectionRandomPhotometricDistortArgs | None
    ) = Field(default_factory=LTDETROrientedObjectDetectionRandomPhotometricDistortArgs)
    random_zoom_out: LTDETROrientedObjectDetectionRandomZoomOutArgs | None = Field(
        default_factory=LTDETROrientedObjectDetectionRandomZoomOutArgs
    )
    random_iou_crop: LTDETROrientedObjectDetectionRandomIoUCropArgs | None = Field(
        default_factory=LTDETROrientedObjectDetectionRandomIoUCropArgs
    )
    random_flip: LTDETROrientedObjectDetectionRandomFlipArgs | None = Field(
        default_factory=LTDETROrientedObjectDetectionRandomFlipArgs
    )
    random_rotate_90: RandomRotate90Args | None = None
    random_rotate: RandomRotationArgs | None = None
    image_size: ImageSizeTuple | Literal["auto"] = "auto"
    resize: ResizeArgs | None = Field(
        default_factory=LTDETROrientedObjectDetectionResizeArgs
    )
    mosaic: LTDETROrientedObjectDetectionMosaicArgs | None = Field(
        default_factory=LTDETROrientedObjectDetectionMosaicArgs
    )
    mixup: LTDETROrientedObjectDetectionMixUpArgs | None = Field(
        default_factory=LTDETROrientedObjectDetectionMixUpArgs
    )
    bbox_params: BboxParams = Field(default_factory=lambda: _bbox_params())
    normalize: NormalizeArgs | Literal["auto"] | None = "auto"

    def resolve_auto(self, model_init_args: dict[str, Any]) -> None:
        image_size = _resolve_auto(self, model_init_args=model_init_args)
        if self.mosaic is not None and self.mosaic.output_size == "auto":
            self.mosaic.output_size = max(image_size)

    def resolve_step_schedule(
        self,
        total_steps: int,
        num_batches_per_epoch_per_device: int,
        gradient_accumulation_steps: int,
    ) -> None:
        resolve_ltdetr_step_schedule_for_augmentation(
            args=self,
            total_steps=total_steps,
            num_batches_per_epoch_per_device=num_batches_per_epoch_per_device,
            gradient_accumulation_steps=gradient_accumulation_steps,
        )


class LTDETROrientedObjectDetectionValTransformArgs(
    LTDETROrientedObjectDetectionTransformArgs
):
    channel_drop: None = None
    num_channels: int | Literal["auto"] = "auto"
    photometric_distort: None = None
    random_zoom_out: None = None
    random_iou_crop: None = None
    random_flip: None = None
    random_rotate_90: None = None
    random_rotate: None = None
    image_size: ImageSizeTuple | Literal["auto"] = "auto"
    resize: ResizeArgs | None = Field(
        default_factory=LTDETROrientedObjectDetectionResizeArgs
    )
    mosaic: None = None
    mixup: None = None
    bbox_params: BboxParams = Field(default_factory=lambda: _bbox_params())
    normalize: NormalizeArgs | Literal["auto"] | None = "auto"

    def resolve_auto(self, model_init_args: dict[str, Any]) -> None:
        _resolve_auto(self, model_init_args=model_init_args)


class LTDETROrientedObjectDetectionTrainTransform(
    LTDETROrientedObjectDetectionTransform
):
    transform_args_cls = LTDETROrientedObjectDetectionTrainTransformArgs
    drop_invalid_inputs = True


class LTDETROrientedObjectDetectionValTransform(LTDETROrientedObjectDetectionTransform):
    transform_args_cls = LTDETROrientedObjectDetectionValTransformArgs


def _bbox_params() -> BboxParams:
    return BboxParams(
        format="yolo",
        label_fields=["class_labels", "indices"],
        **(dict(filter_invalid_bboxes=True) if ALBUMENTATIONS_GEQ_2_0_1 else {}),
        **(dict(clip=True) if ALBUMENTATIONS_GEQ_1_4_5 else {}),
    )


def _resolve_auto(
    args: LTDETROrientedObjectDetectionTrainTransformArgs
    | LTDETROrientedObjectDetectionValTransformArgs,
    model_init_args: dict[str, Any],
) -> ImageSizeTuple:
    """Resolves "auto" values in place and returns the image size."""
    if args.image_size == "auto":
        args.image_size = resolve_image_size_for_patch_size(
            model_init_args,
            default_image_size=(1024, 1024),
            patch_size=model_init_args.get("patch_size"),
        )
    if args.resize is not None:
        height, width = args.image_size
        args.resize.resolve_auto(height=height, width=width)

    if args.normalize == "auto":
        normalize = model_init_args.get("image_normalize", "none")
        if normalize is None:
            args.normalize = None
        elif normalize == "none":
            is_sat493m = "sat493m" in model_init_args.get("model_name", "")
            args.normalize = NormalizeArgs(**(_SAT493M_NORMALIZE if is_sat493m else {}))
        else:
            args.normalize = NormalizeArgs.from_dict(normalize)

    if args.num_channels == "auto":
        args.num_channels = 3 if args.normalize is None else len(args.normalize.mean)
    if args.num_channels != 3:
        raise ValueError(
            "LT-DETR oriented object detection only supports RGB images but "
            f"num_channels is {args.num_channels}."
        )
    return args.image_size
