#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TypedDict, cast

import torch
from lightning_utilities.core.imports import RequirementCache
from PIL.Image import Image as PILImage
from torch import Tensor
from torch.nn import Module
from torchvision.ops import (
    batched_nms,
    box_convert,
    box_iou,
    clip_boxes_to_image,
    remove_small_boxes,
)
from torchvision.transforms.v2 import functional as transforms_functional
from typing_extensions import Self

from lightly_train._data import file_helpers
from lightly_train._pre_post_processing.tiling import tile_image
from lightly_train._task_models.task_model_io import (
    BaseModelOutput,
    RowIndexableOutput,
)
from lightly_train.types import PathLike

# Antialiased bilinear resize on MPS.
TORCH_MPS_ANTIALIAS_RESIZE_AVAILABLE = RequirementCache("torch>=2.7.0")


class ObjectDetectionTorchmetricsPrediction(TypedDict):
    """Single-image prediction in the format expected by TorchMetrics detection
    metrics (for example ``MeanAveragePrecision``).

    Attributes:
        boxes: Shape ``(N, 4)``. ``xyxy`` boxes in original-image pixel coordinates.
        scores: Shape ``(N,)``. Confidence score in ``[0, 1]`` for each detection.
        labels: Shape ``(N,)``, ``int64``. Predicted class id for each detection.
    """

    boxes: Tensor
    scores: Tensor
    labels: Tensor


class ObjectDetectionTorchmetricsTarget(TypedDict):
    """Single-image ground truth in the format expected by TorchMetrics detection
    metrics (for example ``MeanAveragePrecision``).

    Attributes:
        boxes: Shape ``(N, 4)``. ``xyxy`` boxes in original-image pixel coordinates.
        labels: Shape ``(N,)``, ``int64``. Ground truth class id for each box.
    """

    boxes: Tensor
    labels: Tensor


@dataclass
class ObjectDetectionBatchOutput(BaseModelOutput):
    """Raw object detection model output for a batch.

    Attributes:
        logits: Shape ``(B, num_queries, num_classes)``. Pre-sigmoid class logits.
        boxes: Shape ``(B, num_queries, 4)``. Normalized ``cxcywh`` boxes relative to
            the model input size.

    ``B`` counts model input rows. With SAHI, one image has one global row plus one
    row per tile.
    """

    logits: Tensor
    boxes: Tensor


@dataclass
class ObjectDetectionPrediction(RowIndexableOutput):
    """Predictions for one image in original-image ``xyxy`` coordinates.

    Attributes:
        labels: Shape ``(N,)``, ``int64``. Predicted class index for each of the
            ``N`` kept detections.
        bboxes: Shape ``(N, 4)``. ``xyxy`` boxes in original-image pixel coordinates.
        scores: Shape ``(N,)``. Confidence score in ``[0, 1]`` for each detection.

    Supports row filtering, which returns a new prediction::

        kept = prediction[prediction.scores > 0.5]
        cats = prediction[prediction.labels == 17]

    ``len(prediction)`` is the number of fields. Use :attr:`num_detections` instead.
    """

    labels: Tensor
    bboxes: Tensor
    scores: Tensor

    @property
    def num_detections(self) -> int:
        """Number of detections ``N``."""
        return self.num_rows

    def to_torchmetrics(self) -> ObjectDetectionTorchmetricsPrediction:
        """Convert to a format compatible with TorchMetrics.

        Returns:
            A dictionary with keys ``"boxes"``, ``"scores"``, and ``"labels"``.
        """
        return {
            "boxes": self.bboxes,
            "scores": self.scores,
            "labels": self.labels,
        }

    def apply_nms(self, iou_threshold: float) -> Self:
        """Return the detections surviving class-aware non-maximum suppression.

        Suppression is class-aware so that a high-confidence detection cannot hide a
        detection of another class.
        """
        # batched_nms overflows or is not implemented for float16.
        keep: Tensor = batched_nms(
            self.bboxes.float(), self.scores.float(), self.labels, iou_threshold
        )
        return self[keep]

    def drop_overlapping_predictions(
        self, other: ObjectDetectionPrediction, iou_threshold: float
    ) -> Self:
        """Drop detections that overlap a same-label detection in ``other``.

        Args:
            other: The detections to compare against. Never modified.
            iou_threshold:
                IoU above which a detection is dropped if ``other`` holds a detection
                of the same label.
        """
        ious: Tensor = box_iou(self.bboxes, other.bboxes)
        # The same-label check must be applied before reducing over ``other``:
        # reducing first (e.g. via the single max-IoU box) would miss a same-label
        # overlap that is not the strongest one.
        same_label = self.labels[:, None] == other.labels[None, :]
        overlaps_same_label = (same_label & (ious > iou_threshold)).any(dim=1)
        return self[~overlaps_same_label]

    def map_labels(self, mapping: Tensor) -> Self:
        """Return a prediction with each label replaced by ``mapping[label]``.

        Args:
            mapping: Shape ``(num_classes,)``, ``int64``. Class id for each internal
                class id.
        """
        return type(self)(
            labels=mapping[self.labels], bboxes=self.bboxes, scores=self.scores
        )

    @classmethod
    def concat(cls, predictions: Sequence[ObjectDetectionPrediction]) -> Self:
        """Concatenate predictions for the same image, keeping their order."""
        return cls(
            labels=torch.cat([prediction.labels for prediction in predictions], dim=0),
            bboxes=torch.cat([prediction.bboxes for prediction in predictions], dim=0),
            scores=torch.cat([prediction.scores for prediction in predictions], dim=0),
        )


@dataclass
class ObjectDetectionBatchPrediction(RowIndexableOutput):
    """Unfiltered predictions for a batch, ``K`` detections per row.

    Attributes:
        labels: Shape ``(B, K)``, ``int64``. Predicted class id per detection.
        bboxes: Shape ``(B, K, 4)``. ``xyxy`` boxes in target-size coordinates.
        scores: Shape ``(B, K)``. Confidence score in ``[0, 1]``.

    ``B`` counts model input rows. With SAHI, one image has one global row plus one
    row per tile. Row filtering selects model input rows, not detections.
    """

    labels: Tensor
    bboxes: Tensor
    scores: Tensor

    def split(self, num_rows: Sequence[int]) -> list[ObjectDetectionBatchPrediction]:
        """Split rows into consecutive groups of the given sizes."""
        predictions = []
        start = 0
        for rows in num_rows:
            end = start + rows
            predictions.append(
                ObjectDetectionBatchPrediction(
                    labels=self.labels[start:end],
                    bboxes=self.bboxes[start:end],
                    scores=self.scores[start:end],
                )
            )
            start = end
        return predictions

    def row(self, index: int) -> ObjectDetectionPrediction:
        """Return a single row as a flat :class:`ObjectDetectionPrediction`."""
        return ObjectDetectionPrediction(
            labels=self.labels[index],
            bboxes=self.bboxes[index],
            scores=self.scores[index],
        )

    def offset_rows(self, xy: Tensor) -> Self:
        """Return a prediction with each row's boxes shifted by its own offset.

        Args:
            xy: Shape ``(B, 2)``. ``(x, y)`` offset for each row, broadcast over ``K``.
        """
        xy = xy.to(self.bboxes.device)
        offsets = torch.cat([xy, xy], dim=-1).unsqueeze(1)
        return type(self)(
            labels=self.labels, bboxes=self.bboxes + offsets, scores=self.scores
        )

    def flatten(self) -> ObjectDetectionPrediction:
        """Collapse the row dimension: ``(B, K, ...)`` becomes ``(B * K, ...)``."""
        return ObjectDetectionPrediction(
            labels=self.labels.flatten(),
            bboxes=self.bboxes.flatten(0, 1),
            scores=self.scores.flatten(),
        )

    def merge_tiles(
        self,
        tiling: ObjectDetectionTiling,
        *,
        image_size: tuple[int, int],
        threshold: float,
    ) -> ObjectDetectionPrediction:
        """Merge the rows of one tiled image into a single prediction.

        - Row 0 is the global view, rows ``1:`` are the tiles.
        - Tile boxes are shifted to original-image coordinates and clipped to the
          image. Tile boxes without area inside the image are dropped.
        - Class-aware NMS on tile boxes.
        - Tile boxes that overlap a global box of the same label are dropped.
        - Global boxes are never dropped.

        Args:
            tiling: Tiling record from the image's metadata.
            image_size: ``(height, width)`` of the original image.
            threshold: Detections with a score <= threshold are discarded.
        """
        global_row = self.row(0)
        global_prediction = global_row[global_row.scores > threshold]
        tile_flat = self[1:].offset_rows(tiling.coordinates).flatten()
        tile_prediction = tile_flat[tile_flat.scores > threshold]
        # Tiles of images smaller than the tile size are padded.
        tile_prediction = ObjectDetectionPrediction(
            labels=tile_prediction.labels,
            bboxes=clip_boxes_to_image(tile_prediction.bboxes, size=image_size),
            scores=tile_prediction.scores,
        )
        tile_prediction = tile_prediction[
            remove_small_boxes(tile_prediction.bboxes, min_size=1e-6)
        ]
        tile_prediction = tile_prediction.apply_nms(
            tiling.nms_iou_threshold
        ).drop_overlapping_predictions(
            global_prediction, tiling.global_local_iou_threshold
        )
        return ObjectDetectionPrediction.concat([global_prediction, tile_prediction])

    def to_predictions(self) -> list[ObjectDetectionPrediction]:
        """Return one :class:`ObjectDetectionPrediction` per row."""
        return [
            ObjectDetectionPrediction(labels=labels, bboxes=bboxes, scores=scores)
            for labels, bboxes, scores in zip(self.labels, self.bboxes, self.scores)
        ]


@dataclass(frozen=True)
class ObjectDetectionSAHIConfig:
    """SAHI settings for :meth:`ObjectDetectionPreprocessor.preprocess`."""

    overlap: float
    nms_iou_threshold: float
    global_local_iou_threshold: float


@dataclass(frozen=True)
class ObjectDetectionTiling:
    """Record of how the preprocessor tiled one image, and how to merge it back.

    Attributes:
        coordinates: Shape ``(num_tiles, 2)``. Top-left ``(x, y)`` of each tile.
        tile_size: ``(height, width)`` of each tile.
        nms_iou_threshold: IoU used in NMS of the tile predictions.
        global_local_iou_threshold:
            IoU above which a tile box is dropped if it matches a global box of the
            same label.
    """

    coordinates: Tensor
    tile_size: tuple[int, int]
    nms_iou_threshold: float
    global_local_iou_threshold: float

    @property
    def num_tiles(self) -> int:
        return int(self.coordinates.shape[0])


@dataclass(frozen=True)
class ObjectDetectionMetadata:
    """What the preprocessor did to one image, so the postprocessor can undo it.

    Attributes:
        orig_h: Height of the original image in pixels.
        orig_w: Width of the original image in pixels.
        tiling: The tiling record, or ``None`` if the image was not tiled.
    """

    orig_h: int
    orig_w: int
    tiling: ObjectDetectionTiling | None = None

    @property
    def num_rows(self) -> int:
        """Number of model input rows: one for the image plus one per tile."""
        if self.tiling is None:
            return 1
        return 1 + self.tiling.num_tiles

    @property
    def row_sizes(self) -> list[tuple[int, int]]:
        """``(width, height)`` each row is scaled to: original size, then tile size."""
        sizes = [(self.orig_w, self.orig_h)]
        if self.tiling is not None:
            tile_h, tile_w = self.tiling.tile_size
            sizes += [(tile_w, tile_h)] * self.tiling.num_tiles
        return sizes


def decode_object_detection_output(
    *,
    raw: ObjectDetectionBatchOutput,
    target_sizes: Tensor,
    num_top_queries: int,
) -> ObjectDetectionBatchPrediction:
    """Decode raw outputs into the top-scoring ``(query, class)`` pairs per row.

    Args:
        raw: Raw model output.
        target_sizes: Shape ``(B, 2)``. ``(width, height)`` the boxes are scaled to.
        num_top_queries: Number of ``(query, class)`` pairs kept per row.

    Returns:
        ``num_top_queries`` detections per row with ``xyxy`` boxes in
        ``target_sizes`` coordinates and internal class ids. No score thresholding.
    """
    scores = raw.logits.sigmoid()
    num_classes = scores.shape[-1]
    scores, index = scores.flatten(1).topk(num_top_queries, dim=-1)
    labels = index % num_classes
    query_index = index // num_classes
    boxes = box_convert(raw.boxes, in_fmt="cxcywh", out_fmt="xyxy")
    boxes = boxes.gather(1, query_index.unsqueeze(-1).expand(-1, -1, 4))
    boxes = boxes * target_sizes.repeat(1, 2).unsqueeze(1)
    return ObjectDetectionBatchPrediction(labels=labels, bboxes=boxes, scores=scores)


def yolo_to_xyxy(batch_boxes: Sequence[Tensor]) -> list[Tensor]:
    """Convert boxes from normalized ``cxcywh`` to normalized ``xyxy``.

    Args:
        batch_boxes: Per-image boxes of shape ``(N, 4)`` with values in ``[0, 1]``.

    Returns:
        Per-image boxes in normalized ``xyxy`` format.
    """
    converted_boxes = []
    for sample_boxes in batch_boxes:
        cxcywh = sample_boxes
        if cxcywh.ndim == 1:
            cxcywh = cxcywh.reshape(-1, 4)
        converted_boxes.append(box_convert(cxcywh, in_fmt="cxcywh", out_fmt="xyxy"))
    return converted_boxes


def denormalize_xyxy_boxes(
    boxes: Sequence[Tensor],
    sizes: Sequence[tuple[int, int]],
) -> list[Tensor]:
    """Scale normalized ``xyxy`` boxes to pixel coordinates.

    Args:
        boxes: Per-image boxes of shape ``(N, 4)`` with values in ``[0, 1]``.
        sizes: Per-image ``(width, height)`` to scale by.

    Returns:
        Per-image boxes in ``xyxy`` pixel coordinates.
    """
    denormalized_boxes = []
    for sample_boxes, (width, height) in zip(boxes, sizes):
        scale = sample_boxes.new_tensor([width, height, width, height])
        denormalized_boxes.append(sample_boxes * scale)
    return denormalized_boxes


def targets_to_torchmetrics(
    *,
    bboxes: Sequence[Tensor],
    classes: Sequence[Tensor],
    original_sizes: Sequence[tuple[int, int]],
) -> list[ObjectDetectionTorchmetricsTarget]:
    """Convert ground truth boxes into a format compatible with TorchMetrics.

    - Boxes are in ``xyxy`` original-image pixel coordinates.
    - Boxes are clipped to the image and zero-area boxes are dropped, like in the
      train and val transforms.

    Args:
        bboxes:
            Per-image ground truth boxes of shape ``(N, 4)`` in YOLO format
            (normalized ``cxcywh``).
        classes: Per-image ground truth class ids of shape ``(N,)``.
        original_sizes: Per-image ``(width, height)`` of the original image.

    Returns:
        A list with one dictionary per image, with keys ``"boxes"`` and ``"labels"``.
    """
    boxes_xyxy = yolo_to_xyxy(bboxes)
    boxes_denormalized = denormalize_xyxy_boxes(boxes_xyxy, original_sizes)

    targets: list[ObjectDetectionTorchmetricsTarget] = []
    for boxes, labels, (width, height) in zip(
        boxes_denormalized, classes, original_sizes
    ):
        boxes = clip_boxes_to_image(boxes, size=(height, width))
        keep = remove_small_boxes(boxes, min_size=1e-6)
        targets.append({"boxes": boxes[keep], "labels": labels[keep]})
    return targets


class ObjectDetectionPreprocessor(Module):
    """Host image preparation plus dense, batch-friendly preprocessing.

    The work is split in two stages, mirrored by
    :class:`ObjectDetectionPostprocessor`:

    - :meth:`preprocess_image` runs per image on the host and is ragged: it decodes the
      input, validates channels, resizes, and optionally tiles.
    - :meth:`preprocess_batch` runs on a stacked batch and is dense and vectorized.

    :meth:`preprocess` spans both for callers that just want to hand over a list of
    images.
    """

    def __init__(
        self,
        *,
        image_size: tuple[int, int],
        image_normalize: dict[str, tuple[float, ...]] | None,
        expected_input_channels: int,
    ) -> None:
        super().__init__()
        self.image_size = image_size
        self.image_normalize = image_normalize
        self.expected_input_channels = expected_input_channels

    def preprocess_image(
        self,
        image: PathLike | PILImage | Tensor,
        *,
        device: torch.device,
        dtype: torch.dtype,
        sahi_config: ObjectDetectionSAHIConfig | None = None,
    ) -> tuple[Tensor, ObjectDetectionMetadata]:
        """Prepare a single image for the model.

        Args:
            image: Input image as a path, PIL image, or ``(C, H, W)`` tensor.
            device: Device the returned tensor is placed on.
            dtype: Floating point dtype the image is converted to.
            sahi_config:
                If ``None``, the image is resized to ``image_size``. Otherwise the
                resized image is followed by its tiles.

        Returns:
            A ``(metadata.num_rows, C, H, W)`` stack and the image's metadata.
        """
        image_tensor = file_helpers.as_image_tensor(image).to(device)
        orig_h, orig_w = image_tensor.shape[-2:]
        image_tensor = self._to_expected_channels(image_tensor)
        image_tensor = transforms_functional.to_dtype(
            image_tensor, dtype=dtype, scale=True
        )
        global_image = _resize(image_tensor, size=self.image_size).unsqueeze(0)

        if sahi_config is None:
            rows = global_image
            image_tiling = None
        else:
            tiles, coordinates = tile_image(
                image=image_tensor,
                overlap=sahi_config.overlap,
                tile_size=self.image_size,
                padding_mode="pad",
            )
            rows = torch.cat([global_image, tiles])
            image_tiling = ObjectDetectionTiling(
                coordinates=coordinates,
                tile_size=self.image_size,
                nms_iou_threshold=sahi_config.nms_iou_threshold,
                global_local_iou_threshold=sahi_config.global_local_iou_threshold,
            )

        return rows, ObjectDetectionMetadata(
            orig_h=orig_h, orig_w=orig_w, tiling=image_tiling
        )

    def _to_expected_channels(self, image: Tensor) -> Tensor:
        """Expand a grayscale image to ``expected_input_channels``.

        Raises:
            ValueError: If the image cannot be brought to the expected channel count.
        """
        if image.shape[-3] == 1 and self.expected_input_channels > 1:
            return image.expand(self.expected_input_channels, -1, -1)
        if image.shape[-3] != self.expected_input_channels:
            raise ValueError(
                f"Image has {image.shape[-3]} channels but model expects {self.expected_input_channels}."
            )
        return image

    def preprocess_batch(self, batch: Tensor) -> Tensor:
        """Normalize a stacked ``(B, C, H, W)`` batch."""
        if self.image_normalize is None:
            return batch
        return cast(
            Tensor,
            transforms_functional.normalize(
                batch,
                mean=list(self.image_normalize["mean"]),
                std=list(self.image_normalize["std"]),
            ),
        )

    def preprocess(
        self,
        images: Sequence[PathLike | PILImage | Tensor],
        *,
        device: torch.device,
        dtype: torch.dtype,
        sahi_config: ObjectDetectionSAHIConfig | None = None,
    ) -> tuple[Tensor, list[ObjectDetectionMetadata]]:
        """Run :meth:`preprocess_image` per image and :meth:`preprocess_batch` on the
        stacked result.

        Args:
            images: Input images as paths, PIL images, or ``(C, H, W)`` tensors.
            device: Device the returned batch is placed on.
            dtype: Floating point dtype the images are converted to.
            sahi_config: If given, every image is tiled.

        Returns:
            The model input batch and one metadata entry per image. With SAHI, the
            batch has more rows than images.

        Raises:
            ValueError: If ``images`` is empty.
        """
        if not images:
            raise ValueError("images must contain at least one image.")
        prepared = [
            self.preprocess_image(
                image, device=device, dtype=dtype, sahi_config=sahi_config
            )
            for image in images
        ]
        batch = self.preprocess_batch(torch.cat([rows for rows, _ in prepared]))
        return batch, [metadata for _, metadata in prepared]


class ObjectDetectionPostprocessor(Module):
    """Decode raw object detection outputs into typed per-image predictions.

    Mirrors the two stages of :class:`ObjectDetectionPreprocessor`:

    - :meth:`postprocess_batch` runs on the whole batch and is dense and vectorized:
      top-k selection, box conversion, and rescaling.
    - :meth:`postprocess_image` runs per image on the host and is ragged: score
      thresholding and, for tiled images, merging the tiles back together.

    :meth:`postprocess` spans both and returns one prediction per image.
    """

    internal_class_to_class: Tensor

    def __init__(
        self,
        *,
        num_top_queries: int,
        internal_class_to_class: Tensor,
    ) -> None:
        super().__init__()
        self.num_top_queries = num_top_queries
        self.register_buffer(
            "internal_class_to_class", internal_class_to_class, persistent=False
        )

    def postprocess_batch(
        self,
        raw: ObjectDetectionBatchOutput,
        metadata: Sequence[ObjectDetectionMetadata],
    ) -> ObjectDetectionBatchPrediction:
        """Decode raw outputs into unfiltered per-row predictions with internal
        class ids.

        Args:
            raw: Raw model output for all rows in the batch.
            metadata: Per-image metadata as returned by the preprocessor.
        """
        target_sizes = _target_sizes(metadata, device=raw.boxes.device)
        return decode_object_detection_output(
            raw=raw,
            target_sizes=target_sizes,
            num_top_queries=self.num_top_queries,
        )

    def postprocess_image(
        self,
        batch_prediction: ObjectDetectionBatchPrediction,
        metadata: ObjectDetectionMetadata,
        threshold: float,
    ) -> ObjectDetectionPrediction:
        """Filter, merge tiles, and map class ids for one image.

        Args:
            batch_prediction:
                The ``metadata.num_rows`` rows belonging to a single image, as
                returned by :meth:`ObjectDetectionBatchPrediction.split`.
            metadata: The image's metadata as returned by the preprocessor.
            threshold: Detections with a score <= threshold are discarded.
        """
        if metadata.tiling is None:
            row = batch_prediction.row(0)
            prediction = row[row.scores > threshold]
        else:
            prediction = batch_prediction.merge_tiles(
                metadata.tiling,
                image_size=(metadata.orig_h, metadata.orig_w),
                threshold=threshold,
            )

        return prediction.map_labels(self.internal_class_to_class)

    def postprocess(
        self,
        raw: ObjectDetectionBatchOutput,
        metadata: Sequence[ObjectDetectionMetadata],
        threshold: float,
    ) -> list[ObjectDetectionPrediction]:
        """Run :meth:`postprocess_batch` and :meth:`postprocess_image` per image.

        Args:
            raw: Raw model output for all rows in the batch.
            metadata: Per-image metadata as returned by the preprocessor.
            threshold: Detections with a score <= threshold are discarded.
        """
        batch_prediction = self.postprocess_batch(raw, metadata)
        num_rows = [item.num_rows for item in metadata]
        return [
            self.postprocess_image(item_prediction, item, threshold)
            for item_prediction, item in zip(batch_prediction.split(num_rows), metadata)
        ]


def _target_sizes(
    metadata: Sequence[ObjectDetectionMetadata], *, device: torch.device
) -> Tensor:
    """Return the ``(width, height)`` of every row in the batch."""
    sizes = [size for item in metadata for size in item.row_sizes]
    return torch.tensor(sizes, dtype=torch.int64, device=device)


def _resize(image: Tensor, size: tuple[int, int]) -> Tensor:
    """Resizes a floating point (C, H, W) image."""
    if image.device.type == "mps" and not TORCH_MPS_ANTIALIAS_RESIZE_AVAILABLE:
        # Resize in fp32, fp16 is not supported on CPU by all torch versions.
        resized = cast(Tensor, transforms_functional.resize(image.cpu().float(), size))
        return resized.to(device=image.device, dtype=image.dtype)
    return cast(Tensor, transforms_functional.resize(image, size))
