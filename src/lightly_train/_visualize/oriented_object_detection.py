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

from lightly_train._metrics.oriented_box_iou import get_oriented_box_corners
from lightly_train._visualize import utils
from lightly_train.types import OrientedObjectDetectionBatch


@dataclass
class OrientedObjectDetectionTaskStepVisualization:
    batch: OrientedObjectDetectionBatch
    class_names: dict[int, str]
    image_normalize: dict[str, tuple[float, ...]] | None
    max_images: int
    score_threshold: float
    predictions: Sequence[Mapping[str, Tensor]] | None = None

    def create_label_image(self) -> PILImage | None:
        return plot_oriented_object_detection_labels(
            batch=self.batch,
            class_names=self.class_names,
            image_normalize=self.image_normalize,
            max_images=self.max_images,
        )

    def create_prediction_image(self) -> PILImage | None:
        if self.predictions is None:
            return None
        return plot_oriented_object_detection_predictions(
            batch=self.batch,
            predictions=self.predictions,
            class_names=self.class_names,
            image_normalize=self.image_normalize,
            max_images=self.max_images,
            score_threshold=self.score_threshold,
        )


def plot_oriented_object_detection_labels(
    batch: OrientedObjectDetectionBatch,
    class_names: dict[int, str],
    max_images: int,
    image_normalize: dict[str, tuple[float, ...]] | None,
) -> PILImage:
    """Render a grid of images annotated with ground truth boxes.

    Args:
        batch: Oriented object detection batch.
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
    for image, boxes, labels in zip(pil_images, batch["bboxes"], batch["classes"]):
        _draw_oriented_boxes(
            image=image,
            boxes=boxes.cpu(),
            labels=labels.cpu(),
            scores=None,
            class_names=class_names,
        )
    return utils._render_grid(pil_images)


def plot_oriented_object_detection_predictions(
    batch: OrientedObjectDetectionBatch,
    predictions: Sequence[Mapping[str, Tensor]],
    class_names: dict[int, str],
    max_images: int,
    image_normalize: dict[str, tuple[float, ...]] | None,
    score_threshold: float,
) -> PILImage:
    """Render a grid of images annotated with predicted boxes.

    Args:
        batch: Oriented object detection batch.
        predictions:
            Per-image mappings with "labels" of shape (n,), "scores" of shape (n,), and
            "bboxes" of shape (n, 5) in pixels of the batch images.
        class_names: A dict mapping internal class IDs to class names.
        max_images: Maximum number of images to include in the grid.
        image_normalize:
            Optional dict with "mean" and "std" tuples used to denormalize images before
            rendering. If None, images pass through unchanged.
        score_threshold: Minimum score for a predicted box to be shown.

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
        _draw_oriented_boxes(
            image=image,
            boxes=prediction["bboxes"].cpu()[keep],
            labels=prediction["labels"].cpu()[keep],
            scores=scores[keep],
            class_names=class_names,
        )
    return utils._render_grid(pil_images)


def _get_images(
    batch: OrientedObjectDetectionBatch,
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


def _draw_oriented_boxes(
    image: PILImage,
    boxes: Tensor,
    labels: Tensor,
    scores: Tensor | None,
    class_names: dict[int, str],
) -> None:
    """Draw a colored box and class label per instance, in place.

    Args:
        image: RGB PIL image to draw onto.
        boxes: Tensor of shape (n, 5) with (cx, cy, w, h, angle) in pixels and radians.
        labels: Tensor of shape (n,) with internal class ids.
        scores: Optional tensor of shape (n,). Added to the class labels.
        class_names: A dict mapping internal class IDs to class names.
    """
    draw = PILDraw(image)
    for i, corners in enumerate(get_oriented_box_corners(boxes.float()).tolist()):
        class_id = int(labels[i])
        color = utils._get_class_color(class_id)
        points = [tuple(corner) for corner in corners]
        draw.line([*points, points[0]], fill=color, width=2)
        text = class_names.get(class_id, f"Class {class_id}")
        if scores is not None:
            text = f"{text} {float(scores[i]):.2f}"
        # Place the text at the topmost corner.
        x, y = min(points, key=lambda point: point[1])
        utils._draw_bbox_label(draw=draw, x1=x, y1=y, text=text, color=color)
