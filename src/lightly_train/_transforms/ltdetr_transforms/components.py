#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

import copy
from collections.abc import Sequence
from typing import Any, Callable

import numpy as np
from albumentations import (
    BasicTransform,
    Compose,
    DualTransform,
    HorizontalFlip,
    KeypointParams,
    RandomRotate90,
    Rotate,
    VerticalFlip,
)

from lightly_train._configs.validate import no_auto
from lightly_train._transforms.albumentations_helpers import seed_in_worker
from lightly_train._transforms.ltdetr_transforms.transform_args import (
    LTDETRTransformArgs,
)
from lightly_train._transforms.ltdetr_transforms.utils import (
    build_ltdetr_sample_transform_parts,
    is_step_start_or_stop_configured,
    ordered_ltdetr_sample_transforms,
)
from lightly_train._transforms.mosaic import MosaicTransform
from lightly_train._transforms.scale_jitter import ShrinkLargeImages
from lightly_train.types import NDArrayImage

# Large enough to be nonzero after converting the box formats with float32.
_MIN_BBOX_SIDE_PX = 0.01


class StepActivationTracker:
    """Tracks whether the set of active step-scheduled augmentations changed since the
    last dataloader (re)initialization.

    Step-aware transforms and collate functions compose this instead of inheriting the
    bookkeeping, so the "did the active set change → reinitialize the loader" logic
    lives in a single place. ``active_status_at_step`` returns the tuple of active
    flags for a given step; a change in that tuple is what requires the dataloader to
    be reinitialized.
    """

    def __init__(
        self, active_status_at_step: Callable[[int], tuple[bool, ...]]
    ) -> None:
        self._active_status_at_step = active_status_at_step
        self._step = 0
        self._current_active_status = active_status_at_step(self._step)

    @property
    def step(self) -> int:
        return self._step

    def set_step(self, step: int) -> None:
        self._step = step

    def requires_dataloader_reinitialization(self) -> bool:
        return self._active_status_at_step(self._step) != self._current_active_status

    def mark_dataloader_as_reinitialized(self) -> None:
        self._current_active_status = self._active_status_at_step(self._step)


class StepScheduledCompose:
    """Step-aware albumentations ``Compose`` for LT-DETR sample transforms.

    Builds the effective per-sample pipeline for the current training step and caches
    it, since the step-scheduled parts only toggle at a few step boundaries. Also owns
    the optional mosaic augmentation. This is a reusable component that sample
    transforms (object detection, and any future LT-DETR task) *hold* rather than
    inherit from.
    """

    def __init__(
        self,
        transform_args: LTDETRTransformArgs,
        max_size: tuple[int, int] | None = None,
    ) -> None:
        """
        Args:
            max_size:
                If set, images are not resized and normalized. Only images with more
                than height * width pixels are shrunk. The collate function must resize
                and normalize them.
        """
        self.transform_args = transform_args
        self._transform_parts = build_ltdetr_sample_transform_parts(transform_args)
        self._bbox_params = transform_args.bbox_params
        if max_size is not None:
            self._transform_parts["resize"] = ShrinkLargeImages(
                max_height=max_size[0], max_width=max_size[1]
            )
            self._transform_parts["normalize"] = None
            if self._bbox_params is not None:
                # These limits refer to the final size. Only drop degenerate boxes, they
                # fail the validation in albumentations.
                self._bbox_params = copy.copy(self._bbox_params)
                self._bbox_params.min_area = 0.0
                self._bbox_params.min_width = _MIN_BBOX_SIDE_PX
                self._bbox_params.min_height = _MIN_BBOX_SIDE_PX
                self._bbox_params.max_accept_ratio = None
        self.photometric_distort = self._transform_parts["photometric_distort"]
        self.random_zoom_out = self._transform_parts["random_zoom_out"]
        self.random_iou_crop = self._transform_parts["random_iou_crop"]

        self._mosaic: MosaicTransform | None = None
        if transform_args.mosaic is not None:
            self._mosaic = MosaicTransform(
                output_size=no_auto(transform_args.mosaic.output_size),
                max_size=transform_args.mosaic.max_size,
                rotation_range=transform_args.mosaic.rotation_range,
                translation_range=transform_args.mosaic.translation_range,
                scaling_range=transform_args.mosaic.scaling_range,
                fill_value=int(transform_args.mosaic.fill_value),
                max_cached_images=transform_args.mosaic.max_cached_images,
                random_pop=transform_args.mosaic.random_pop,
            )

        # Rebuilding an albumentations Compose for every sample is unnecessary
        # because these step-aware sample transforms only change at a few step
        # boundaries. Cache the effective pipelines and reuse them per worker.
        self._compose_cache: dict[tuple[bool, bool, bool], Compose] = {}
        self._activation = StepActivationTracker(
            self._get_transform_active_status_at_step
        )

    @property
    def step(self) -> int:
        return self._activation.step

    @property
    def mosaic(self) -> MosaicTransform | None:
        return self._mosaic

    def _is_photometric_distort_active_at_step(self, step: int) -> bool:
        return (
            self.photometric_distort is not None
            and self.transform_args.photometric_distort is not None
            and self.transform_args.photometric_distort.prob > 0.0
            and self.transform_args.photometric_distort.is_active(step)
        )

    def _is_random_zoom_out_active_at_step(self, step: int) -> bool:
        return (
            self.random_zoom_out is not None
            and self.transform_args.random_zoom_out is not None
            and self.transform_args.random_zoom_out.prob > 0.0
            and self.transform_args.random_zoom_out.is_active(step)
        )

    def _is_random_iou_crop_active_at_step(self, step: int) -> bool:
        return (
            self.random_iou_crop is not None
            and self.transform_args.random_iou_crop is not None
            and self.transform_args.random_iou_crop.prob > 0.0
            and self.transform_args.random_iou_crop.is_active(step)
        )

    def _is_mosaic_active_at_step(self, step: int) -> bool:
        if (
            self.mosaic is None
            or self.transform_args.mosaic is None
            or self.transform_args.mosaic.prob <= 0.0
        ):
            return False
        return self.transform_args.mosaic.is_active(step)

    def should_apply_mosaic(self) -> bool:
        return (
            self._is_mosaic_active_at_step(self.step)
            and np.random.random() < self.transform_args.mosaic.prob  # type: ignore[union-attr]
        )

    def _get_transform_active_status_at_step(
        self, step: int
    ) -> tuple[bool, bool, bool, bool]:
        return (
            self._is_photometric_distort_active_at_step(step),
            self._is_random_zoom_out_active_at_step(step),
            self._is_random_iou_crop_active_at_step(step),
            self._is_mosaic_active_at_step(step),
        )

    def _get_transform_cache_key(
        self, *, step: int, skip_zoomout_ioucrop: bool
    ) -> tuple[bool, bool, bool]:
        return (
            self._is_photometric_distort_active_at_step(step),
            (
                self._is_random_zoom_out_active_at_step(step)
                and not skip_zoomout_ioucrop
            ),
            (
                self._is_random_iou_crop_active_at_step(step)
                and not skip_zoomout_ioucrop
            ),
        )

    def _build_transform(self, key: tuple[bool, bool, bool]) -> Compose:
        photometric_distort_active, random_zoom_out_active, random_iou_crop_active = key
        transforms = ordered_ltdetr_sample_transforms(
            self._transform_parts,
            photometric_distort_active=photometric_distort_active,
            random_zoom_out_active=random_zoom_out_active,
            random_iou_crop_active=random_iou_crop_active,
        )

        return Compose(
            transforms,
            bbox_params=self._bbox_params,
        )

    def get_transform(self, *, skip_zoomout_ioucrop: bool) -> Compose:
        cache_key = self._get_transform_cache_key(
            step=self.step,
            skip_zoomout_ioucrop=skip_zoomout_ioucrop,
        )
        if cache_key not in self._compose_cache:
            # Mosaic samples need the current active pipeline without
            # RandomZoomOut/RandomIoUCrop, so keep that variant cached too.
            self._compose_cache[cache_key] = self._build_transform(cache_key)
        transform = self._compose_cache[cache_key]
        seed_in_worker(transform)
        return transform

    def set_step(self, step: int) -> None:
        self._activation.set_step(step)

    def uses_step_dependent_worker_state(self) -> bool:
        return (
            (
                self.transform_args.photometric_distort is not None
                and self.transform_args.photometric_distort.prob > 0.0
                and is_step_start_or_stop_configured(
                    self.transform_args.photometric_distort
                )
            )
            or (
                self.transform_args.random_zoom_out is not None
                and self.transform_args.random_zoom_out.prob > 0.0
                and is_step_start_or_stop_configured(
                    self.transform_args.random_zoom_out
                )
            )
            or (
                self.transform_args.random_iou_crop is not None
                and self.transform_args.random_iou_crop.prob > 0.0
                and is_step_start_or_stop_configured(
                    self.transform_args.random_iou_crop
                )
            )
            or (
                self.transform_args.mosaic is not None
                and self.transform_args.mosaic.prob > 0.0
                and is_step_start_or_stop_configured(self.transform_args.mosaic)
            )
        )

    def requires_dataloader_reinitialization(self) -> bool:
        return self._activation.requires_dataloader_reinitialization()

    def mark_dataloader_as_reinitialized(self) -> None:
        self._activation.mark_dataloader_as_reinitialized()


class KeypointAwareStepScheduledCompose(StepScheduledCompose):
    def __init__(
        self,
        transform_args: LTDETRTransformArgs,
        keypoints_are_box_corners: bool = False,
    ) -> None:
        """
        Args:
            keypoints_are_box_corners:
                If False, flips and rotations move keypoints as pixel indices, like in
                COCO: 0 is the first pixel and width - 1 the last one. If True, they
                move keypoints like boxes, which use 0 and width.
        """
        super().__init__(transform_args)
        self._keypoints_are_box_corners = keypoints_are_box_corners

    def _build_transform(self, key: tuple[bool, bool, bool]) -> Compose:
        transforms = super()._build_transform(key).transforms
        if self._keypoints_are_box_corners:
            transforms = _align_keypoints_with_bboxes(transforms)
        return Compose(
            transforms,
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
