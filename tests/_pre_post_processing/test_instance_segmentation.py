#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

import pytest
import torch

from lightly_train._pre_post_processing import instance_segmentation
from lightly_train._pre_post_processing.instance_segmentation import (
    InstanceSegmentationPrediction,
)


def test_combine_instance_segmentation_tiles() -> None:
    masks_global = torch.zeros(1, 8, 8, dtype=torch.bool)
    masks_global[0, :2, :2] = True
    labels_global = torch.tensor([2])
    scores_global = torch.tensor([0.8])

    masks_tiles = torch.zeros(3, 8, 8, dtype=torch.bool)
    masks_tiles[0, 2:4, 2:4] = True
    masks_tiles[1, 4:6, 4:6] = True
    masks_tiles[2, 6:, 6:] = True
    labels_tiles = torch.tensor([0, 0, 1])
    scores_tiles = torch.tensor([0.2, 0.9, 0.5])

    labels_out, masks_out, scores_out = (
        instance_segmentation.combine_instance_segmentation_tiles(
            pred_global={
                "labels": labels_global,
                "masks": masks_global,
                "scores": scores_global,
            },
            pred_tiles={
                "labels": labels_tiles,
                "masks": masks_tiles,
                "scores": scores_tiles,
            },
            nms_iou_threshold=0.5,
            global_local_iou_threshold=0.5,
        )
    )

    torch.testing.assert_close(scores_out, torch.tensor([0.8, 0.9, 0.5, 0.2]))
    torch.testing.assert_close(labels_out, torch.tensor([2, 0, 1, 0]))
    torch.testing.assert_close(
        masks_out, torch.cat([masks_global, masks_tiles[[1, 2, 0]]], dim=0)
    )


def test_combine_instance_segmentation_tiles__suppresses_same_label_overlap() -> None:
    masks_global = torch.zeros(0, 8, 8, dtype=torch.bool)
    labels_global = torch.empty(0, dtype=torch.long)
    scores_global = torch.empty(0)
    masks_tiles = torch.zeros(2, 8, 8, dtype=torch.bool)
    masks_tiles[:, 2:6, 2:6] = True
    labels_tiles = torch.tensor([1, 1])
    scores_tiles = torch.tensor([0.7, 0.9])

    labels_out, masks_out, scores_out = (
        instance_segmentation.combine_instance_segmentation_tiles(
            pred_global={
                "labels": labels_global,
                "masks": masks_global,
                "scores": scores_global,
            },
            pred_tiles={
                "labels": labels_tiles,
                "masks": masks_tiles,
                "scores": scores_tiles,
            },
            nms_iou_threshold=0.5,
            global_local_iou_threshold=0.5,
        )
    )

    torch.testing.assert_close(labels_out, torch.tensor([1]))
    torch.testing.assert_close(scores_out, torch.tensor([0.9]))
    torch.testing.assert_close(masks_out, masks_tiles[1:2])


def test_combine_instance_segmentation_tiles__keeps_different_label_overlap() -> None:
    masks_global = torch.zeros(0, 8, 8, dtype=torch.bool)
    labels_global = torch.empty(0, dtype=torch.long)
    scores_global = torch.empty(0)
    masks_tiles = torch.zeros(2, 8, 8, dtype=torch.bool)
    masks_tiles[:, 2:6, 2:6] = True
    labels_tiles = torch.tensor([1, 2])
    scores_tiles = torch.tensor([0.7, 0.9])

    labels_out, masks_out, scores_out = (
        instance_segmentation.combine_instance_segmentation_tiles(
            pred_global={
                "labels": labels_global,
                "masks": masks_global,
                "scores": scores_global,
            },
            pred_tiles={
                "labels": labels_tiles,
                "masks": masks_tiles,
                "scores": scores_tiles,
            },
            nms_iou_threshold=0.5,
            global_local_iou_threshold=0.5,
        )
    )

    torch.testing.assert_close(labels_out, torch.tensor([2, 1]))
    torch.testing.assert_close(scores_out, torch.tensor([0.9, 0.7]))
    torch.testing.assert_close(masks_out, masks_tiles[[1, 0]])


def test_combine_instance_segmentation_tiles__suppresses_same_label_global_overlap() -> (
    None
):
    masks_global = torch.zeros(1, 8, 8, dtype=torch.bool)
    masks_global[0, 2:6, 2:6] = True
    labels_global = torch.tensor([1])
    scores_global = torch.tensor([0.8])
    masks_tiles = torch.zeros(3, 8, 8, dtype=torch.bool)
    masks_tiles[0, 2:6, 2:6] = True
    masks_tiles[1, 2:6, 2:6] = True
    masks_tiles[2, :2, :2] = True
    labels_tiles = torch.tensor([1, 2, 1])
    scores_tiles = torch.tensor([0.9, 0.7, 0.6])

    labels_out, masks_out, scores_out = (
        instance_segmentation.combine_instance_segmentation_tiles(
            pred_global={
                "labels": labels_global,
                "masks": masks_global,
                "scores": scores_global,
            },
            pred_tiles={
                "labels": labels_tiles,
                "masks": masks_tiles,
                "scores": scores_tiles,
            },
            nms_iou_threshold=1.0,
            global_local_iou_threshold=0.5,
        )
    )

    torch.testing.assert_close(labels_out, torch.tensor([1, 2, 1]))
    torch.testing.assert_close(scores_out, torch.tensor([0.8, 0.7, 0.6]))
    torch.testing.assert_close(
        masks_out, torch.cat([masks_global, masks_tiles[[1, 2]]], dim=0)
    )


def test_combine_instance_segmentation_tiles__suppresses_lower_iou_same_label_global() -> (
    None
):
    # The tile mask overlaps a different-label global mask most strongly, but also
    # overlaps a same-label global mask above the threshold. It must be suppressed
    # based on the same-label overlap, not the single strongest (different-label)
    # match.
    masks_global = torch.zeros(2, 8, 8, dtype=torch.bool)
    masks_global[0, 2:6, 2:6] = True  # different label, IoU == 1.0 with the tile mask
    masks_global[1, 2:6, 2:5] = True  # same label, IoU == 0.75 with the tile mask
    labels_global = torch.tensor([2, 1])
    scores_global = torch.tensor([0.9, 0.8])
    masks_tiles = torch.zeros(1, 8, 8, dtype=torch.bool)
    masks_tiles[0, 2:6, 2:6] = True
    labels_tiles = torch.tensor([1])
    scores_tiles = torch.tensor([0.7])

    labels_out, masks_out, scores_out = (
        instance_segmentation.combine_instance_segmentation_tiles(
            pred_global={
                "labels": labels_global,
                "masks": masks_global,
                "scores": scores_global,
            },
            pred_tiles={
                "labels": labels_tiles,
                "masks": masks_tiles,
                "scores": scores_tiles,
            },
            nms_iou_threshold=0.5,
            global_local_iou_threshold=0.5,
        )
    )

    torch.testing.assert_close(labels_out, labels_global)
    torch.testing.assert_close(masks_out, masks_global)
    torch.testing.assert_close(scores_out, scores_global)


def test_combine_instance_segmentation_tiles__keeps_same_label_low_global_overlap() -> (
    None
):
    masks_global = torch.zeros(1, 8, 8, dtype=torch.bool)
    masks_global[0, 2:6, 2:6] = True
    labels_global = torch.tensor([1])
    scores_global = torch.tensor([0.8])
    masks_tiles = torch.zeros(1, 8, 8, dtype=torch.bool)
    masks_tiles[0, :2, :2] = True
    labels_tiles = torch.tensor([1])
    scores_tiles = torch.tensor([0.9])

    labels_out, masks_out, scores_out = (
        instance_segmentation.combine_instance_segmentation_tiles(
            pred_global={
                "labels": labels_global,
                "masks": masks_global,
                "scores": scores_global,
            },
            pred_tiles={
                "labels": labels_tiles,
                "masks": masks_tiles,
                "scores": scores_tiles,
            },
            nms_iou_threshold=0.5,
            global_local_iou_threshold=0.5,
        )
    )

    torch.testing.assert_close(labels_out, torch.tensor([1, 1]))
    torch.testing.assert_close(scores_out, torch.tensor([0.8, 0.9]))
    torch.testing.assert_close(masks_out, torch.cat([masks_global, masks_tiles], dim=0))


def test_combine_instance_segmentation_tiles__handles_empty_tile_predictions() -> None:
    masks_global = torch.zeros(1, 8, 8, dtype=torch.bool)
    masks_global[0, 2:6, 2:6] = True
    labels_global = torch.tensor([1])
    scores_global = torch.tensor([0.8])
    labels_tiles = torch.empty(0, dtype=torch.long)
    masks_tiles = torch.empty(0, 8, 8, dtype=torch.bool)
    scores_tiles = torch.empty(0)

    labels_out, masks_out, scores_out = (
        instance_segmentation.combine_instance_segmentation_tiles(
            pred_global={
                "labels": labels_global,
                "masks": masks_global,
                "scores": scores_global,
            },
            pred_tiles={
                "labels": labels_tiles,
                "masks": masks_tiles,
                "scores": scores_tiles,
            },
            nms_iou_threshold=0.5,
            global_local_iou_threshold=0.5,
        )
    )

    torch.testing.assert_close(labels_out, labels_global)
    torch.testing.assert_close(masks_out, masks_global)
    torch.testing.assert_close(scores_out, scores_global)


def test_combine_instance_segmentation_tiles__handles_empty_predictions() -> None:
    labels_global = torch.empty(0, dtype=torch.long)
    masks_global = torch.empty(0, 8, 8, dtype=torch.bool)
    scores_global = torch.empty(0)
    labels_tiles = torch.empty(0, dtype=torch.long)
    masks_tiles = torch.empty(0, 8, 8, dtype=torch.bool)
    scores_tiles = torch.empty(0)

    labels_out, masks_out, scores_out = (
        instance_segmentation.combine_instance_segmentation_tiles(
            pred_global={
                "labels": labels_global,
                "masks": masks_global,
                "scores": scores_global,
            },
            pred_tiles={
                "labels": labels_tiles,
                "masks": masks_tiles,
                "scores": scores_tiles,
            },
            nms_iou_threshold=0.5,
            global_local_iou_threshold=0.5,
        )
    )

    assert labels_out.shape == (0,)
    assert masks_out.shape == (0, 8, 8)
    assert scores_out.shape == (0,)
    assert labels_out.dtype == labels_global.dtype
    assert masks_out.dtype == masks_global.dtype
    assert scores_out.dtype == scores_global.dtype


def test_combine_instance_segmentation_tiles__keeps_end_of_suppression_chain() -> None:
    # A overlaps B and B overlaps C, but A does not overlap C. Greedy NMS drops B,
    # so B cannot suppress C.
    masks_tiles = torch.zeros(3, 1, 10, dtype=torch.bool)
    masks_tiles[0, 0, 0:4] = True
    masks_tiles[1, 0, 1:6] = True
    masks_tiles[2, 0, 3:8] = True
    labels_tiles = torch.tensor([0, 0, 0])
    scores_tiles = torch.tensor([0.9, 0.8, 0.7])

    labels_out, masks_out, scores_out = (
        instance_segmentation.combine_instance_segmentation_tiles(
            pred_global={
                "labels": torch.empty(0, dtype=torch.long),
                "masks": torch.zeros(0, 1, 10, dtype=torch.bool),
                "scores": torch.empty(0),
            },
            pred_tiles={
                "labels": labels_tiles,
                "masks": masks_tiles,
                "scores": scores_tiles,
            },
            nms_iou_threshold=0.4,
            global_local_iou_threshold=0.5,
        )
    )

    torch.testing.assert_close(scores_out, torch.tensor([0.9, 0.7]))
    torch.testing.assert_close(masks_out, masks_tiles[[0, 2]])


class TestInstanceSegmentationPrediction:
    def test_apply_nms(self) -> None:
        masks = torch.zeros(3, 4, 4, dtype=torch.bool)
        masks[:, :2, :2] = True
        prediction = InstanceSegmentationPrediction(
            labels=torch.tensor([0, 0, 1]),
            masks=masks,
            scores=torch.tensor([0.5, 0.9, 0.7]),
        )

        kept = prediction.apply_nms(iou_threshold=0.5)

        torch.testing.assert_close(kept.labels, torch.tensor([0, 1]))
        torch.testing.assert_close(kept.scores, torch.tensor([0.9, 0.7]))

    def test_apply_nms__empty(self) -> None:
        prediction = InstanceSegmentationPrediction(
            labels=torch.empty(0, dtype=torch.long),
            masks=torch.zeros(0, 4, 4, dtype=torch.bool),
            scores=torch.empty(0),
        )

        assert prediction.apply_nms(iou_threshold=0.5).num_rows == 0

    def test_drop_overlapping_predictions(self) -> None:
        masks = torch.zeros(2, 4, 4, dtype=torch.bool)
        masks[0, :2, :2] = True
        masks[1, 2:, 2:] = True
        prediction = InstanceSegmentationPrediction(
            labels=torch.tensor([0, 0]), masks=masks, scores=torch.tensor([0.9, 0.8])
        )
        # The strongest overlap of mask 0 has another label, the weaker one matches.
        other_masks = torch.zeros(2, 4, 4, dtype=torch.bool)
        other_masks[0, :2, :2] = True
        other_masks[1, :2, :1] = True
        other = InstanceSegmentationPrediction(
            labels=torch.tensor([1, 0]),
            masks=other_masks,
            scores=torch.tensor([0.9, 0.9]),
        )

        kept = prediction.drop_overlapping_predictions(other, iou_threshold=0.4)

        torch.testing.assert_close(kept.masks, masks[1:])

    def test_drop_overlapping_predictions__empty_other(self) -> None:
        prediction = InstanceSegmentationPrediction(
            labels=torch.tensor([0]),
            masks=torch.ones(1, 4, 4, dtype=torch.bool),
            scores=torch.tensor([0.9]),
        )
        other = InstanceSegmentationPrediction(
            labels=torch.empty(0, dtype=torch.long),
            masks=torch.zeros(0, 4, 4, dtype=torch.bool),
            scores=torch.empty(0),
        )

        kept = prediction.drop_overlapping_predictions(other, iou_threshold=0.5)

        assert kept.num_rows == 1

    def test_concat(self) -> None:
        first = InstanceSegmentationPrediction(
            labels=torch.tensor([1]),
            masks=torch.ones(1, 2, 2, dtype=torch.bool),
            scores=torch.tensor([0.3]),
        )
        second = InstanceSegmentationPrediction(
            labels=torch.tensor([0]),
            masks=torch.zeros(1, 2, 2, dtype=torch.bool),
            scores=torch.tensor([0.9]),
        )

        merged = InstanceSegmentationPrediction.concat([first, second])

        torch.testing.assert_close(merged.labels, torch.tensor([1, 0]))
        torch.testing.assert_close(merged.scores, torch.tensor([0.3, 0.9]))
        torch.testing.assert_close(merged.masks, torch.cat([first.masks, second.masks]))


def test__mask_iou() -> None:
    generator = torch.Generator().manual_seed(0)
    masks1 = torch.rand(4, 6, 7, generator=generator) > 0.5
    masks2 = torch.rand(3, 6, 7, generator=generator) > 0.5
    masks2[0] = False
    masks1[0] = False

    ious = instance_segmentation._mask_iou(masks1, masks2)

    expected = torch.zeros(4, 3)
    for i in range(4):
        for j in range(3):
            union = (masks1[i] | masks2[j]).sum()
            if union > 0:
                expected[i, j] = (masks1[i] & masks2[j]).sum() / union
    torch.testing.assert_close(ious, expected)


def test__mask_iou__autocast() -> None:
    # bf16 cannot represent 257, so the matmul must not run in bf16.
    masks = torch.ones(1, 257, dtype=torch.bool)

    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        ious = instance_segmentation._mask_iou(masks, masks)

    torch.testing.assert_close(ious, torch.ones(1, 1))


@pytest.mark.parametrize("seed", range(20))
def test__class_aware_nms__matches_greedy(seed: int) -> None:
    generator = torch.Generator().manual_seed(seed)
    n = 30
    ious = torch.rand(n, n, generator=generator)
    ious = (ious + ious.T) / 2
    labels = torch.randint(0, 3, (n,), generator=generator)
    scores = torch.rand(n, generator=generator)

    keep = instance_segmentation._class_aware_nms(
        ious=ious, labels=labels, scores=scores, iou_threshold=0.5
    )

    expected: list[int] = []
    for i in scores.argsort(descending=True).tolist():
        if all(labels[i] != labels[k] or ious[k, i] <= 0.5 for k in expected):
            expected.append(i)
    assert keep.tolist() == expected
