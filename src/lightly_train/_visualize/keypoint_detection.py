#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from PIL.Image import Image as PILImage
from PIL.ImageDraw import ImageDraw as PILDraw
from torch import Tensor
from torchvision.transforms import functional as torchvision_functional

from lightly_train._visualize import utils
from lightly_train.types import KeypointDetectionBatch

_KEYPOINT_RADIUS = 3


@dataclass
class KeypointDetectionTaskStepVisualization:
    batch: KeypointDetectionBatch
    class_names: dict[int, str]
    image_normalize: dict[str, tuple[float, ...]] | None
    max_images: int
    score_threshold: float
    predictions: Sequence[Mapping[str, Tensor]] | None = None

    def create_label_image(self) -> PILImage | None:
        return plot_keypoint_detection_labels(
            batch=self.batch,
            class_names=self.class_names,
            image_normalize=self.image_normalize,
            max_images=self.max_images,
        )

    def create_prediction_image(self) -> PILImage | None:
        if self.predictions is None:
            return None
        return plot_keypoint_detection_predictions(
            batch=self.batch,
            predictions=self.predictions,
            class_names=self.class_names,
            image_normalize=self.image_normalize,
            max_images=self.max_images,
            score_threshold=self.score_threshold,
        )


def plot_keypoint_detection_labels(
    batch: KeypointDetectionBatch,
    class_names: dict[int, str],
    max_images: int,
    image_normalize: dict[str, tuple[float, ...]] | None,
) -> PILImage:
    """Render a grid of images annotated with ground truth keypoints and boxes.

    Args:
        batch: Keypoint detection batch.
        class_names: A dict mapping internal class IDs to class names.
        max_images: Maximum number of images to include in the grid.
        image_normalize:
            Optional dict with "mean" and "std" tuples used to denormalize images before
            rendering. If None, images pass through unchanged.

    Returns:
        A single PIL image containing up to max_images annotated images arranged in a
        grid.
    """
    pil_images = _get_images(
        batch=batch, max_images=max_images, image_normalize=image_normalize
    )
    for i, image in enumerate(pil_images):
        labels = batch["classes"][i].cpu()
        keypoints = batch["keypoints"][i].cpu()
        _draw_keypoints(
            image=image,
            keypoints=keypoints * keypoints.new_tensor(image.size),
            is_labeled=batch["keypoint_visibility"][i].cpu() > 0,
            labels=labels,
        )
        utils._draw_labeled_boxes(
            image=image,
            bboxes_xyxy=utils._cxcywh_to_xyxy(
                boxes=batch["bboxes"][i].cpu(), w=image.size[0], h=image.size[1]
            ),
            labels=labels,
            scores=None,
            class_names=class_names,
        )
    return utils._render_grid(pil_images)


def plot_keypoint_detection_predictions(
    batch: KeypointDetectionBatch,
    predictions: Sequence[Mapping[str, Tensor]],
    class_names: dict[int, str],
    max_images: int,
    image_normalize: dict[str, tuple[float, ...]] | None,
    score_threshold: float,
) -> PILImage:
    """Render a grid of images annotated with predicted keypoints.

    Boxes are drawn around the keypoints of every instance.

    Args:
        batch: Keypoint detection batch.
        predictions:
            Per-image mappings with "labels" of shape (n,), "scores" of shape (n,), and
            normalized "keypoints" of shape (n, n_keypoints, 2).
        class_names: A dict mapping internal class IDs to class names.
        max_images: Maximum number of images to include in the grid.
        image_normalize:
            Optional dict with "mean" and "std" tuples used to denormalize images before
            rendering. If None, images pass through unchanged.
        score_threshold: Minimum score for a predicted instance to be shown.

    Returns:
        A single PIL image containing up to max_images annotated images arranged in a
        grid.
    """
    pil_images = _get_images(
        batch=batch, max_images=max_images, image_normalize=image_normalize
    )
    for image, prediction in zip(pil_images, predictions):
        scores = prediction["scores"].float().cpu()
        keep = scores >= score_threshold
        labels = prediction["labels"].cpu()[keep]
        keypoints = prediction["keypoints"].float().cpu()[keep]
        keypoints = keypoints * keypoints.new_tensor(image.size)
        _draw_keypoints(
            image=image,
            keypoints=keypoints,
            is_labeled=labels.new_ones(keypoints.shape[:2]).bool(),
            labels=labels,
        )
        utils._draw_labeled_boxes(
            image=image,
            bboxes_xyxy=keypoints.new_tensor(
                [
                    [*instance.amin(dim=0).tolist(), *instance.amax(dim=0).tolist()]
                    for instance in keypoints
                ]
            ).reshape(-1, 4),
            labels=labels,
            scores=scores[keep],
            class_names=class_names,
        )
    return utils._render_grid(pil_images)


def _get_images(
    batch: KeypointDetectionBatch,
    max_images: int,
    image_normalize: dict[str, tuple[float, ...]] | None,
) -> list[PILImage]:
    pil_images = []
    for image in batch["image"][:max_images].float().cpu():
        if image_normalize is not None:
            image = utils._denormalize_image(
                image=image, mean=image_normalize["mean"], std=image_normalize["std"]
            )
        pil_images.append(torchvision_functional.to_pil_image(image).convert("RGB"))
    return pil_images


def _draw_keypoints(
    image: PILImage, keypoints: Tensor, is_labeled: Tensor, labels: Tensor
) -> None:
    """Draw the labeled keypoints in the color of the class, in place.

    Args:
        image: RGB PIL image to draw onto.
        keypoints: Tensor of shape (n, n_keypoints, 2) in pixels.
        is_labeled: Boolean tensor of shape (n, n_keypoints).
        labels: Tensor of shape (n,) with internal class ids.
    """
    draw = PILDraw(image)
    for instance, mask, label in zip(keypoints, is_labeled, labels.tolist()):
        for x, y in instance[mask].tolist():
            draw.ellipse(
                [
                    x - _KEYPOINT_RADIUS,
                    y - _KEYPOINT_RADIUS,
                    x + _KEYPOINT_RADIUS,
                    y + _KEYPOINT_RADIUS,
                ],
                fill=utils._get_class_color(label),
                outline=(255, 255, 255),
            )
