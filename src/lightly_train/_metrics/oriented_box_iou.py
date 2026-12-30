#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

import torch
from torch import Tensor

# Number of box pairs that are intersected at once. Limits the memory usage.
_CHUNK_SIZE = 100_000


def oriented_box_iou(boxes1: Tensor, boxes2: Tensor) -> Tensor:
    """Calculate the exact IoU between all pairs of oriented boxes.

    Args:
        boxes1:
            Tensor with shape (N, 5) and (cx, cy, w, h, angle) coordinates. Angle is in
            radians, clockwise in the image. Must be on a device that supports float64.
        boxes2:
            Tensor with shape (M, 5) in the same format.

    Returns:
        Tensor with shape (N, M).
    """
    # Clipping is not reliable in float32 for boxes that are almost identical.
    boxes1, boxes2 = boxes1.double(), boxes2.double()
    areas1 = boxes1[:, 2] * boxes1[:, 3]
    areas2 = boxes2[:, 2] * boxes2[:, 3]

    # Only boxes with overlapping circumscribed circles can intersect.
    radii1 = boxes1[:, 2:4].norm(dim=-1) / 2
    radii2 = boxes2[:, 2:4].norm(dim=-1) / 2
    distances = (boxes1[:, None, :2] - boxes2[None, :, :2]).norm(dim=-1)
    is_candidate = (
        (distances < radii1[:, None] + radii2[None])
        & (areas1[:, None] > 0)
        & (areas2[None] > 0)
    )
    indices1, indices2 = is_candidate.nonzero(as_tuple=True)

    intersections = torch.zeros_like(distances)
    for chunk1, chunk2 in zip(indices1.split(_CHUNK_SIZE), indices2.split(_CHUNK_SIZE)):
        intersections[chunk1, chunk2] = _get_intersection_areas(
            boxes1[chunk1], boxes2[chunk2]
        )
    unions = areas1[:, None] + areas2[None] - intersections
    return torch.where(unions > 0, intersections / unions, 0.0).clamp(0, 1)


def get_oriented_box_corners(boxes: Tensor) -> Tensor:
    """Returns the corners of (cx, cy, w, h, angle) boxes in consecutive order.

    Args:
        boxes: Tensor with shape (*, 5). Angle is in radians, clockwise in the image.

    Returns:
        Tensor with shape (*, 4, 2).
    """
    cos, sin = boxes[..., 4].cos(), boxes[..., 4].sin()
    half_w = torch.stack([cos, sin], dim=-1) * boxes[..., 2:3] / 2
    half_h = torch.stack([-sin, cos], dim=-1) * boxes[..., 3:4] / 2
    offsets = [-half_w - half_h, half_w - half_h, half_w + half_h, half_h - half_w]
    return boxes[..., None, :2] + torch.stack(offsets, dim=-2)


def _get_intersection_areas(boxes1: Tensor, boxes2: Tensor) -> Tensor:
    """Returns the intersection areas of P box pairs with shape (P,).

    The intersection of two rectangles is a convex polygon. Its vertices are the corners
    of each box inside of the other box and the crossings of the edges.
    """
    # Coordinates relative to the pair keep the precision for large images.
    centers = (boxes1[:, :2] + boxes2[:, :2]) / 2
    boxes1 = torch.cat([boxes1[:, :2] - centers, boxes1[:, 2:]], dim=-1)
    boxes2 = torch.cat([boxes2[:, :2] - centers, boxes2[:, 2:]], dim=-1)
    corners1 = get_oriented_box_corners(boxes1)
    corners2 = get_oriented_box_corners(boxes2)
    crossings, is_crossing = _get_edge_crossings(corners1, corners2)
    vertices = torch.cat([corners1, corners2, crossings], dim=1)  # (P, 24, 2)
    is_vertex = torch.cat(
        [_is_inside(corners1, boxes2), _is_inside(corners2, boxes1), is_crossing],
        dim=1,
    )
    return _get_convex_polygon_areas(vertices, is_vertex)


def _is_inside(points: Tensor, boxes: Tensor) -> Tensor:
    """Returns a mask with shape (P, K) for points with shape (P, K, 2)."""
    cos, sin = boxes[:, 4:5].cos(), boxes[:, 4:5].sin()
    x, y = (points - boxes[:, None, :2]).unbind(dim=-1)
    # Include points on the border despite rounding errors.
    limits = boxes[:, None, 2:4] / 2 + 1e-9 * boxes[:, None, 2:4].amax(-1, True)
    return ((x * cos + y * sin).abs() <= limits[..., 0]) & (
        (y * cos - x * sin).abs() <= limits[..., 1]
    )


def _get_edge_crossings(corners1: Tensor, corners2: Tensor) -> tuple[Tensor, Tensor]:
    """Returns the crossings of all edge pairs with shape (P, 16, 2) and their mask."""
    starts1, starts2 = corners1[:, :, None], corners2[:, None]
    edges1 = corners1.roll(-1, dims=1)[:, :, None] - starts1
    edges2 = corners2.roll(-1, dims=1)[:, None] - starts2
    offsets = starts2 - starts1
    denominators = _cross(edges1, edges2)
    # The ends of the overlap of parallel edges are corners.
    is_parallel = denominators.abs() <= 1e-12 * (
        edges1.norm(dim=-1) * edges2.norm(dim=-1)
    )
    denominators = torch.where(is_parallel, 1.0, denominators)
    t1 = _cross(offsets, edges2) / denominators
    t2 = _cross(offsets, edges1) / denominators
    is_crossing = ~is_parallel & (t1 >= 0) & (t1 <= 1) & (t2 >= 0) & (t2 <= 1)
    crossings = starts1 + t1[..., None] * edges1
    return crossings.flatten(1, 2), is_crossing.flatten(1, 2)


def _get_convex_polygon_areas(vertices: Tensor, is_vertex: Tensor) -> Tensor:
    """Returns the areas of P convex polygons with shape (P,).

    Args:
        vertices: Vertices in any order with shape (P, K, 2). Can contain duplicates.
        is_vertex: Mask with shape (P, K). Other vertices are ignored.
    """
    counts = is_vertex.sum(dim=1).clamp(min=1)
    centers = (vertices * is_vertex[..., None]).sum(dim=1) / counts[:, None]
    # Ignored vertices are moved to the center, where they don't add to the area.
    offsets = (vertices - centers[:, None]) * is_vertex[..., None]
    angles = torch.atan2(offsets[..., 1], offsets[..., 0])
    angles = angles.masked_fill(~is_vertex, torch.inf)
    order = angles.argsort(dim=1)
    offsets = offsets.gather(1, order[..., None].expand_as(offsets))
    # The last vertex is followed by the first one.
    is_last = (
        torch.arange(offsets.shape[1], device=counts.device) == counts[:, None] - 1
    )
    next_offsets = torch.where(
        is_last[..., None], offsets[:, :1], offsets.roll(-1, dims=1)
    )
    return _cross(offsets, next_offsets).sum(dim=1).abs() / 2


def _cross(a: Tensor, b: Tensor) -> Tensor:
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
