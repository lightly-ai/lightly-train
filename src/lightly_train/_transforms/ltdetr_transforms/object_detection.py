#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

import math
from typing import Literal

import numpy as np
import torch
from albumentations import BboxParams, Compose, OneOf, Resize
from albumentations.pytorch.transforms import ToTensorV2
from pydantic import ConfigDict, PrivateAttr
from typing_extensions import NotRequired

from lightly_train._configs.validate import no_auto
from lightly_train._transforms.batch_transform import BatchReplayCompose, BatchTransform
from lightly_train._transforms.copyblend import CopyBlend
from lightly_train._transforms.ltdetr_transforms.components import (
    StepActivationTracker,
    StepScheduledCompose,
)
from lightly_train._transforms.ltdetr_transforms.utils import (
    build_ltdetr_sample_transform_parts,
    filter_degenerate_yolo_boxes,
    filter_normalized_cxcywh_min_size,
    normalize_bboxes_and_labels,
)
from lightly_train._transforms.mixup import MixUp
from lightly_train._transforms.normalize import NormalizeDtypeAware
from lightly_train._transforms.scale_jitter import (
    ScaleJitter,
    generate_discrete_sizes,
)
from lightly_train._transforms.task_transform import (
    TaskCollateFunction,
    TaskTransform,
    TaskTransformArgs,
    TaskTransformInput,
    TaskTransformOutput,
)
from lightly_train._transforms.transform import (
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
    NDArrayBBoxes,
    NDArrayClasses,
    NDArrayImage,
    ObjectDetectionBatch,
    ObjectDetectionDatasetItem,
)

# Shows out-of-memory errors right away. Two steps because the optimizer state is only
# allocated at the end of the first step.
_NUM_LARGEST_SCALE_JITTER_SIZE_STEPS = 2

# Images are only shrunk before batching if they have more than twice the pixels of the
# largest batch size. Limits memory while most images are resized only once.
_MAX_PIXELS_FACTOR = 2


class LTDETRObjectDetectionTransformInput(TaskTransformInput):
    image: NDArrayImage
    bboxes: NotRequired[NDArrayBBoxes]
    class_labels: NotRequired[NDArrayClasses]


class LTDETRObjectDetectionTransformOutput(TaskTransformOutput):
    image: NDArrayImage
    bboxes: NotRequired[NDArrayBBoxes]
    class_labels: NotRequired[NDArrayClasses]


class LTDETRObjectDetectionTransformArgs(TaskTransformArgs):
    """Transform arguments for LT-DETR object detection.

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
    copyblend: CopyBlendArgs | None = None
    mosaic: MosaicArgs | None = None
    scale_jitter: ScaleJitterArgs | None = None
    resize: ResizeArgs | None
    bbox_params: BboxParams | None
    normalize: NormalizeArgs | Literal["auto"] | None
    min_bbox_size_px: float = 0.0

    # Necessary for BboxParams, which are not serializable by pydantic.
    model_config = ConfigDict(arbitrary_types_allowed=True)

    _scale_jitter_max_size: tuple[int, int] | None = PrivateAttr(default=None)

    @property
    def scale_jitter_max_size(self) -> tuple[int, int] | None:
        """Largest (height, width) of all batches if the collate function resizes images.

        None if images are resized with resize before batching.
        """
        return self._scale_jitter_max_size

    def _resolve_scale_jitter_max_size(self, image_size: tuple[int, int]) -> None:
        """Resolve scale_jitter_max_size and the mosaic output size that depends on it.

        Must be called after scale_jitter and before resize and mosaic are resolved.
        """
        scale_jitter = self.scale_jitter
        if (
            scale_jitter is None
            or scale_jitter.prob <= 0.0
            or self.resize is None
            or self.resize.height != "auto"
            or self.resize.width != "auto"
        ):
            return

        sizes = generate_discrete_sizes(
            sizes=no_auto(scale_jitter.sizes),
            target_size=image_size if scale_jitter.sizes is None else None,
            scale_range=scale_jitter.scale_range,
            num_scales=scale_jitter.num_scales,
            divisible_by=no_auto(scale_jitter.divisible_by),
        )
        heights, widths = zip(image_size, *sizes)
        self._scale_jitter_max_size = (max(heights), max(widths))

        if self.mosaic is not None and self.mosaic.output_size == "auto":
            output_size = max(self._scale_jitter_max_size) // 2
            if self.mosaic.max_size is not None:
                # Keep every max_size valid that is larger than half of the image size.
                output_size = min(output_size, self.mosaic.max_size - 1)
            self.mosaic.output_size = max(output_size, max(image_size) // 2)


class LTDETRObjectDetectionTransform(TaskTransform):
    transform_args_cls: type[LTDETRObjectDetectionTransformArgs] = (
        LTDETRObjectDetectionTransformArgs
    )

    def __init__(
        self,
        transform_args: LTDETRObjectDetectionTransformArgs,
    ) -> None:
        super().__init__(transform_args=transform_args)
        self.transform_args: LTDETRObjectDetectionTransformArgs = transform_args
        # The step-scheduling and Compose-caching machinery is a component the
        # transform holds, not a base class it inherits from.
        max_size = transform_args.scale_jitter_max_size
        if max_size is not None:
            factor = math.sqrt(_MAX_PIXELS_FACTOR)
            max_size = (int(max_size[0] * factor), int(max_size[1] * factor))
        self._transform_compose = StepScheduledCompose(
            transform_args, max_size=max_size
        )

    def set_step(self, step: int) -> None:
        self._transform_compose.set_step(step)

    def uses_step_dependent_worker_state(self) -> bool:
        return self._transform_compose.uses_step_dependent_worker_state()

    def requires_dataloader_reinitialization(self) -> bool:
        return self._transform_compose.requires_dataloader_reinitialization()

    def mark_dataloader_as_reinitialized(self) -> None:
        self._transform_compose.mark_dataloader_as_reinitialized()

    def __call__(
        self, input: LTDETRObjectDetectionTransformInput
    ) -> LTDETRObjectDetectionTransformOutput:
        image = input["image"]
        bboxes = input["bboxes"]
        class_labels = input["class_labels"]

        if self._transform_compose.should_apply_mosaic():
            image, bboxes, class_labels, _, _ = self._transform_compose.mosaic(  # type: ignore[misc]
                image, bboxes, class_labels
            )

            # MosaicTransform clips boxes to the canvas but keeps degenerate boxes
            # (zero width/height). Filter them before passing to albumentations.
            bboxes, class_labels, _ = filter_degenerate_yolo_boxes(
                bboxes=bboxes, class_labels=class_labels
            )

            transform = self._transform_compose.get_transform(skip_zoomout_ioucrop=True)
        else:
            transform = self._transform_compose.get_transform(
                skip_zoomout_ioucrop=False
            )

        transformed = transform(image=image, bboxes=bboxes, class_labels=class_labels)

        bboxes, class_labels = normalize_bboxes_and_labels(
            transformed["bboxes"], transformed["class_labels"]
        )

        return {
            "image": transformed["image"],
            "bboxes": bboxes,
            "class_labels": class_labels,
        }


class LTDETRObjectDetectionCollateFunction(TaskCollateFunction):
    def __init__(
        self,
        split: Literal["train", "val"],
        transform_args: LTDETRObjectDetectionTransformArgs,
    ):
        super().__init__(split, transform_args)
        self.transform_args: LTDETRObjectDetectionTransformArgs = transform_args

        # Resizes batches without scale jitter.
        self.resize: BatchTransform | None = None
        self.normalize: _ImageNormalize | None = None
        self.scale_jitter: BatchReplayCompose | None = None
        self.largest_scale_jitter: BatchReplayCompose | None = None
        self.mixup: MixUp | None = None
        self.copyblend: CopyBlend | None = None

        if self.transform_args.mixup is not None:
            self.mixup = MixUp()

        if self.transform_args.copyblend is not None:
            resize = self.transform_args.resize
            self.copyblend = CopyBlend(
                area_threshold=self.transform_args.copyblend.area_threshold,
                num_objects=self.transform_args.copyblend.num_objects,
                expand_ratios=self.transform_args.copyblend.expand_ratios,
                area_threshold_image_size=(
                    no_auto(self.transform_args.image_size)
                    if resize is None
                    else (no_auto(resize.height), no_auto(resize.width))
                ),
            )

        if self.transform_args.scale_jitter_max_size is not None:
            height, width = no_auto(self.transform_args.image_size)
            self.resize = BatchTransform(
                Compose(
                    transforms=[Resize(height=height, width=width)],
                    bbox_params=self.transform_args.bbox_params,
                )
            )
            self.normalize = _ImageNormalize(self.transform_args)

        if self.transform_args.scale_jitter is not None:
            scale_jitter = ScaleJitter(
                sizes=no_auto(self.transform_args.scale_jitter.sizes),
                target_size=(
                    no_auto(self.transform_args.image_size)
                    if self.transform_args.scale_jitter.sizes is None
                    else None
                ),
                scale_range=self.transform_args.scale_jitter.scale_range,
                num_scales=self.transform_args.scale_jitter.num_scales,
                divisible_by=no_auto(self.transform_args.scale_jitter.divisible_by),
                p=self.transform_args.scale_jitter.prob,
            )
            transform: ScaleJitter | OneOf = scale_jitter
            if (
                self.transform_args.scale_jitter_max_size is not None
                and 0.0 < scale_jitter.p < 1.0
            ):
                # Batches without scale jitter must be resized to the image size.
                # OneOf uses the probabilities of the transforms as weights.
                height, width = no_auto(self.transform_args.image_size)
                transform = OneOf(
                    [
                        scale_jitter,
                        Resize(height=height, width=width, p=1.0 - scale_jitter.p),
                    ],
                    p=1.0,
                )
            self.scale_jitter = BatchReplayCompose(
                transforms=[transform],
                bbox_params=self.transform_args.bbox_params,
            )
            batch_sizes = list(zip(scale_jitter.heights, scale_jitter.widths))
            if (
                self.transform_args.scale_jitter.prob < 1.0
                or self.transform_args.scale_jitter.step_stop is not None
            ):
                # Batches without scale jitter use the image size.
                batch_sizes.append(no_auto(self.transform_args.image_size))
            largest_size = max(batch_sizes, key=lambda size: size[0] * size[1])
            self.largest_scale_jitter = BatchReplayCompose(
                transforms=[ScaleJitter(sizes=[largest_size], p=1.0)],
                bbox_params=self.transform_args.bbox_params,
            )

        # Reinit bookkeeping is a shared primitive the collate holds, not inherited.
        self._activation = StepActivationTracker(
            self._get_transform_active_status_at_step
        )

        self.to_tensor = BatchTransform(
            Compose(
                transforms=[ToTensorV2()],
                bbox_params=self.transform_args.bbox_params,
            )
        )

    def _is_mixup_active_at_step(self, step: int) -> bool:
        if self.transform_args.mixup is None or self.transform_args.mixup.prob <= 0.0:
            return False
        return self.transform_args.mixup.is_active(step)

    def _should_apply_mixup(self) -> bool:
        return (
            self.transform_args.mixup is not None
            and self._is_mixup_active_at_step(self._activation.step)
            and np.random.random() < self.transform_args.mixup.prob
        )

    def _is_copyblend_active_at_step(self, step: int) -> bool:
        if (
            self.copyblend is None
            or self.transform_args.copyblend is None
            or self.transform_args.copyblend.prob <= 0.0
        ):
            return False
        return self.transform_args.copyblend.is_active(step)

    def _is_scale_jitter_active_at_step(self, step: int) -> bool:
        if (
            self.scale_jitter is None
            or self.transform_args.scale_jitter is None
            or self.transform_args.scale_jitter.prob <= 0.0
        ):
            return False
        return self.transform_args.scale_jitter.is_active(step)

    def _is_largest_scale_jitter_size_active_at_step(self, step: int) -> bool:
        return (
            self.split == "train"
            and step < _NUM_LARGEST_SCALE_JITTER_SIZE_STEPS
            and self._is_scale_jitter_active_at_step(step)
        )

    def _should_apply_copyblend(self) -> bool:
        return (
            self.transform_args.copyblend is not None
            and self._is_copyblend_active_at_step(self._activation.step)
            and np.random.random() < self.transform_args.copyblend.prob
        )

    def _get_transform_active_status_at_step(
        self, step: int
    ) -> tuple[bool, bool, bool, bool]:
        return (
            self._is_scale_jitter_active_at_step(step),
            self._is_largest_scale_jitter_size_active_at_step(step),
            self._is_mixup_active_at_step(step),
            self._is_copyblend_active_at_step(step),
        )

    def uses_step_dependent_worker_state(self) -> bool:
        return (
            self._is_largest_scale_jitter_size_active_at_step(0)
            or (
                self.scale_jitter is not None
                and self.transform_args.scale_jitter is not None
                and self.transform_args.scale_jitter.prob > 0.0
                and self.transform_args.scale_jitter.step_stop is not None
            )
            or (
                self.mixup is not None
                and self.transform_args.mixup is not None
                and self.transform_args.mixup.prob > 0.0
                and (
                    self.transform_args.mixup.step_start != 0
                    or self.transform_args.mixup.step_stop is not None
                )
            )
            or (
                self.copyblend is not None
                and self.transform_args.copyblend is not None
                and self.transform_args.copyblend.prob > 0.0
                and (
                    self.transform_args.copyblend.step_start != 0
                    or self.transform_args.copyblend.step_stop is not None
                )
            )
        )

    def set_step(self, step: int) -> None:
        self._activation.set_step(step)

    def requires_dataloader_reinitialization(self) -> bool:
        return self._activation.requires_dataloader_reinitialization()

    def mark_dataloader_as_reinitialized(self) -> None:
        self._activation.mark_dataloader_as_reinitialized()

    def __call__(self, batch: list[ObjectDetectionDatasetItem]) -> ObjectDetectionBatch:
        augment_batch = [
            {
                "image": item["image"],
                "bboxes": item["bboxes"],
                "class_labels": item["classes"],
            }
            for item in batch
        ]

        # Mixup and copyblend need images with the same size.
        if (
            self.largest_scale_jitter is not None
            and self._is_largest_scale_jitter_size_active_at_step(self._activation.step)
        ):
            augment_batch = self.largest_scale_jitter(batch=augment_batch)
        elif self.scale_jitter is not None and self._is_scale_jitter_active_at_step(
            self._activation.step
        ):
            augment_batch = self.scale_jitter(batch=augment_batch)
        elif self.resize is not None:
            augment_batch = self.resize(augment_batch)

        for item in augment_batch:
            # Some albumentations versions return lists of tuples instead of arrays.
            item["bboxes"], item["class_labels"] = normalize_bboxes_and_labels(
                item["bboxes"], item["class_labels"]
            )
            item["bboxes"] = item["bboxes"].reshape(-1, 4)
            if self.normalize is not None:
                item["image"] = self.normalize(item["image"])  # type: ignore[arg-type]

        if (
            self.mixup is not None
            and len(augment_batch) >= 2
            and self._should_apply_mixup()
        ):
            augment_batch = self.mixup(batch=augment_batch)
        elif (
            self.copyblend is not None
            and len(augment_batch) > 0
            and self._should_apply_copyblend()
        ):
            # CopyBlend currently operates on bounding boxes as normalized YOLO
            # coordinates in (cx, cy, w, h) format.
            augment_batch = self.copyblend(batch=augment_batch)

        augment_batch = self.to_tensor(augment_batch)

        for item in augment_batch:
            # Some albumentations versions return lists of tuples instead of arrays.
            item["bboxes"], item["class_labels"] = normalize_bboxes_and_labels(
                item["bboxes"], item["class_labels"]
            )
            item["bboxes"] = item["bboxes"].reshape(-1, 4)

        image = torch.stack([item["image"] for item in augment_batch])  # type: ignore
        # Albumentations ToTensorV2 only converts images/masks to tensors. We have to
        # convert the remaining items manually.
        bboxes = [torch.from_numpy(item["bboxes"]).float() for item in augment_batch]
        classes = [
            torch.from_numpy(item["class_labels"]).long() for item in augment_batch
        ]

        # Drop boxes made too small by the batch-level transforms (mixup,
        # copyblend, scale-jitter, ToTensorV2). Uses the final image size so
        # the threshold is in the same units as the boxes at this stage.
        height, width = image.shape[-2:]
        for index, (item_bboxes, item_classes) in enumerate(zip(bboxes, classes)):
            keep = filter_normalized_cxcywh_min_size(
                item_bboxes,
                image_size=(height, width),
                min_size_px=self.transform_args.min_bbox_size_px,
            )
            bboxes[index] = item_bboxes[keep]
            classes[index] = item_classes[keep]

        out = ObjectDetectionBatch(
            image_path=[item["image_path"] for item in batch],
            image=image,
            bboxes=bboxes,
            classes=classes,
            original_size=[item["original_size"] for item in batch],
        )
        return out


class _ImageNormalize:
    """Same as the to_float and normalize sample transforms but faster for uint8."""

    def __init__(self, transform_args: LTDETRObjectDetectionTransformArgs) -> None:
        parts = build_ltdetr_sample_transform_parts(transform_args)
        self._to_float = parts["to_float"]
        self._normalize = parts["normalize"]
        self._normalize_uint8: NormalizeDtypeAware | None = None
        if self._normalize is not None:
            self._normalize_uint8 = NormalizeDtypeAware(
                mean=self._normalize.mean,
                std=self._normalize.std,
                max_pixel_value=255.0,
            )

    def __call__(self, image: NDArrayImage) -> NDArrayImage:
        if image.dtype == np.uint8 and self._normalize_uint8 is not None:
            return self._normalize_uint8(image=image)["image"]  # type: ignore[no-any-return]
        image = self._to_float(image=image)["image"]
        if self._normalize is not None:
            image = self._normalize(image=image)["image"]
        return image
