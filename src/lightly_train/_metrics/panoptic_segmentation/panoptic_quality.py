#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

from __future__ import annotations

from collections.abc import Sequence

from torch import Tensor
from torchmetrics import Metric as TorchmetricsMetric

try:
    from torchmetrics.detection import (  # type: ignore[attr-defined]
        PanopticQuality as TorchmetricsPanopticQuality,
    )

    _PANOPTIC_QUALITY_AVAILABLE = True
except ImportError:
    TorchmetricsPanopticQuality = object  # type: ignore[assignment, misc]
    _PANOPTIC_QUALITY_AVAILABLE = False

from lightly_train._metrics.metric_args import MetricArgs


class PanopticQualityArgs(MetricArgs):
    """Panoptic Quality metric for panoptic segmentation."""

    def get_torchmetrics_instances(  # type: ignore[override]
        self,
        *,
        prefix: str,
        classwise: bool,
        thing_class_names: Sequence[str],
        stuff_class_names: Sequence[str],
        things: Sequence[int],
        stuffs: Sequence[int],
    ) -> dict[str, TorchmetricsMetric]:
        """Create PanopticQuality metric instance for panoptic segmentation.

        Args:
            classwise: If True, compute per-class metrics
            things: List of thing class IDs
            stuffs: List of stuff class IDs

        Returns:
            Dictionary with single "pq" key containing the metric instance
        """
        metrics: dict[str, TorchmetricsMetric] = {}

        metrics["pq"] = PanopticQuality(
            prefix=prefix,
            thing_class_names=thing_class_names,
            stuff_class_names=stuff_class_names,
            things=things,
            stuffs=stuffs,
            classwise=classwise,
            return_sq_and_rq=True,
        )

        return metrics

    def supports_classwise(self) -> bool:
        return True

    def get_metric_names(self) -> list[str]:
        return ["pq", "sq", "rq"]


class PanopticQuality(TorchmetricsPanopticQuality):  # type: ignore[misc]
    """Wrapper around torchmetrics PanopticQuality to flatten results in a single-level
    dictionary."""

    def __init__(
        self,
        *,
        prefix: str,
        things: Sequence[int],
        stuffs: Sequence[int],
        thing_class_names: Sequence[str],
        stuff_class_names: Sequence[str],
        classwise: bool,
        return_sq_and_rq: bool = False,
    ) -> None:
        if not _PANOPTIC_QUALITY_AVAILABLE:
            raise ImportError(
                "PanopticQuality requires a newer version of torchmetrics. "
                "Please upgrade: pip install -U torchmetrics"
            )
        super().__init__(
            things=things,
            stuffs=stuffs,
            return_sq_and_rq=return_sq_and_rq,
            # We always compute per-class metrics because we need them to handle the
            # ignore class.
            return_per_class=True,
        )
        self.prefix = prefix
        self.thing_class_names = thing_class_names
        self.stuff_class_names = stuff_class_names
        self.classwise = classwise
        self.class_id_to_name = {
            class_id: name
            for class_id, name in zip(
                list(things) + list(stuffs),
                list(thing_class_names) + list(stuff_class_names),
            )
        }

    def compute(self) -> dict[str, Tensor]:  # type: ignore
        metrics = super().compute()
        metrics = metrics[:-1]  # Exclude ignore class
        # Only average over classes that appear in the predictions or targets, same as
        # torchmetrics does if return_per_class=False.
        counts = self.true_positives + self.false_positives + self.false_negatives
        observed = counts[:-1] > 0
        # Fall back to all classes, which are all zero, if nothing was observed.
        observed_metrics = metrics[observed] if observed.any() else metrics
        result: dict[str, Tensor] = {}
        if self.return_sq_and_rq:
            result[f"{self.prefix}/pq"] = observed_metrics[:, 0].mean()
            result[f"{self.prefix}/sq"] = observed_metrics[:, 1].mean()
            result[f"{self.prefix}/rq"] = observed_metrics[:, 2].mean()
        else:
            result[f"{self.prefix}/pq"] = observed_metrics[:, 0].mean()

        if self.classwise:
            if self.return_sq_and_rq:
                # Metrics has shape (num_classes, 3)
                for class_id in range(len(metrics)):
                    class_name = self.class_id_to_name[class_id]
                    result[f"{self.prefix}_classwise/pq_{class_name}"] = metrics[
                        class_id, 0
                    ]
                    result[f"{self.prefix}_classwise/sq_{class_name}"] = metrics[
                        class_id, 1
                    ]
                    result[f"{self.prefix}_classwise/rq_{class_name}"] = metrics[
                        class_id, 2
                    ]
            else:
                # Metrics has shape (num_classes,)
                for class_id in range(len(metrics)):
                    class_name = self.class_id_to_name[class_id]
                    result[f"{self.prefix}_classwise/pq_{class_name}"] = metrics[
                        class_id
                    ]
        return result
