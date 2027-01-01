#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

import math
from enum import Enum
from pathlib import Path
from typing import Any, Literal, Union

import torch
from pydantic import ConfigDict, Field, field_validator
from rich.console import Console
from rich.markdown import Markdown
from torch import Tensor
from typing_extensions import Annotated, TypedDict

from lightly_train._commands import data_helpers
from lightly_train._configs.config import PydanticConfig
from lightly_train._data.coco_object_detection_dataset import (
    COCOObjectDetectionDataArgs,
)
from lightly_train._data.yolo_object_detection_dataset import (
    YOLOObjectDetectionDataArgs,
)
from lightly_train._metrics.detection.task_metric import ObjectDetectionTaskMetricArgs
from lightly_train._pre_post_processing.object_detection import (
    ObjectDetectionSAHIConfig,
)
from lightly_train._task_models.task_model import TaskModel
from lightly_train.types import PathLike


class BenchmarkObjectDetectionBatch(TypedDict):
    """Decoded benchmark batch. Images are not preprocessed yet.

    Attributes:
        image_path: Path of each image.
        image: ``(C, H, W)`` uint8 tensor per image, in its original size.
        bboxes: Normalized ``cxcywh`` ground truth boxes per image.
        classes: Internal ground truth class ids per image.
        original_size: ``(width, height)`` per image.
    """

    image_path: list[str]
    image: list[Tensor]
    bboxes: list[Tensor]
    classes: list[Tensor]
    original_size: list[tuple[int, int]]


class BenchmarkSAHIArgs(PydanticConfig):
    """SAHI settings. Defaults match ``predict_sahi()``."""

    overlap: float = Field(default=0.2, ge=0.0, lt=1.0)
    nms_iou_threshold: float = Field(default=0.3, ge=0.0, le=1.0)
    global_local_iou_threshold: float = Field(default=0.1, ge=0.0, le=1.0)

    def to_sahi_config(self) -> ObjectDetectionSAHIConfig:
        """Return the config the preprocessor consumes."""
        return ObjectDetectionSAHIConfig(**self.model_dump())


class CpuDeviceInfo(PydanticConfig):
    """Information about CPU device used for benchmarking."""

    device_type: Literal["cpu"] = "cpu"
    cpu_model: str | None = None
    cpu_threads: int | None = None
    ram_gb: float | None = None


class CudaDeviceInfo(PydanticConfig):
    """Information about CUDA device used for benchmarking."""

    device_type: Literal["cuda"] = "cuda"
    # GPU fields
    gpu_name: str | None = None
    gpu_memory_gb: float | None = None
    cuda_version: str | None = None
    cudnn_version: str | None = None
    # System fields
    cpu_model: str | None = None
    cpu_threads: int | None = None
    ram_gb: float | None = None


class MpsDeviceInfo(PydanticConfig):
    """Information about MPS (Apple silicon GPU) device used for benchmarking."""

    device_type: Literal["mps"] = "mps"
    cpu_model: str | None = None
    cpu_threads: int | None = None
    ram_gb: float | None = None


DeviceInfo = Union[CpuDeviceInfo, CudaDeviceInfo, MpsDeviceInfo]


class TimingMethod(str, Enum):
    """How the forward pass is timed.

    - ``CUDA_EVENT``: GPU time between two CUDA events on the backend's stream. Includes
      GPU idle time while the CPU launches kernels. Excludes device synchronization.
    - ``WALL_CLOCK``: host time between two device synchronizations.
    """

    CUDA_EVENT = "cuda_event"
    WALL_CLOCK = "wall_clock"


class DescriptiveStatistics(PydanticConfig):
    """Descriptive statistics for a series of measurements."""

    min: float
    max: float
    mean: float
    median: float
    std: float


class BenchmarkStatistics(PydanticConfig):
    """All computed statistics from a benchmark run."""

    latency_batch_s: DescriptiveStatistics
    latency_image_s: DescriptiveStatistics
    throughput_img_s: DescriptiveStatistics
    throughput_batch_s: DescriptiveStatistics


class BenchmarkTimingResult(PydanticConfig):
    """Timing results from a benchmark run."""

    method: TimingMethod
    batch_times_s: list[float]
    total_s: float
    statistics: BenchmarkStatistics


class BenchmarkResult(PydanticConfig):
    """Result of a benchmark run."""

    out: str
    model_name: str | None
    model_class: str
    backend_args: BenchmarkBackendArgs
    device_info: Annotated[DeviceInfo, Field(discriminator="device_type")]
    dataset_name: str
    dataset_size: int
    num_images: int
    batch_size: int
    warmup_steps: int
    steps: int | None
    sahi_args: BenchmarkSAHIArgs | None = None
    metric_args: ObjectDetectionTaskMetricArgs = Field(
        default_factory=ObjectDetectionTaskMetricArgs
    )
    metric_values: dict[str, float]
    timing: BenchmarkTimingResult

    def to_markdown(self) -> str:
        """Return the benchmark report as a markdown string."""
        run_name = Path(self.out).name
        lines: list[str] = []

        lines.append(f"# Benchmark Report — {run_name}")
        lines.append("")

        # Run Config.
        lines.append("## Run Config")
        lines.append("")
        lines.append(f"- **Model**: {self.model_name or 'N/A'}")
        lines.append(f"- **Model class**: {self.model_class}")
        ba = self.backend_args
        backend_str: str = ba.format
        if isinstance(ba, ONNXBackendArgs):
            backend_str = f"{ba.format} ({ba.provider.value})"
        if getattr(ba, "compile", False):
            backend_str += ", compiled"
        backend_str += f", {ba.precision.value}"
        lines.append(f"- **Backend**: {backend_str}")
        lines.append(
            f"- **Dataset**: {self.dataset_name} "
            f"({self.num_images}/{self.dataset_size} images)"
        )
        lines.append(f"- **Batch Size**: {self.batch_size}")
        lines.append(f"- **Warmup Steps**: {self.warmup_steps}")
        steps_str = str(self.steps) if self.steps is not None else "all"
        lines.append(f"- **Steps**: {steps_str}")
        # Tiled and untiled runs measure different pipelines, so the report has to say
        # which one it is.
        if self.sahi_args is None:
            lines.append("- **SAHI**: disabled")
        else:
            lines.append(
                f"- **SAHI**: overlap {self.sahi_args.overlap}, "
                f"NMS IoU {self.sahi_args.nms_iou_threshold}, "
                f"global/local IoU {self.sahi_args.global_local_iou_threshold}"
            )
        lines.append("")

        # Device Info.
        lines.append("## Device Info")
        lines.append("")
        di = self.device_info
        lines.append(f"- **Device**: {di.device_type}")
        if isinstance(di, CudaDeviceInfo):
            lines.append(f"- **GPU**: {di.gpu_name}")
            if di.gpu_memory_gb is not None:
                lines.append(f"- **GPU Memory**: {di.gpu_memory_gb:.1f} GB")
            if di.cuda_version:
                lines.append(f"- **CUDA**: {di.cuda_version}")
            if di.cudnn_version:
                lines.append(f"- **cuDNN**: {di.cudnn_version}")
        if di.cpu_model:
            lines.append(f"- **CPU**: {di.cpu_model}")
        if di.cpu_threads:
            lines.append(f"- **CPU Threads**: {di.cpu_threads}")
        if di.ram_gb is not None:
            lines.append(f"- **RAM**: {di.ram_gb:.1f} GB")
        lines.append("")

        # Performance Metrics.
        lines.append("## Performance Metrics")
        lines.append("")

        lines.append("| Metric | Value |")
        lines.append("| --- | ---: |")
        for key, value in self.metric_values.items():
            if key.startswith("val_metric_classwise/"):
                continue
            label = _metric_key_to_label(key)
            lines.append(f"| {label} | {value:.4f} |")
        lines.append("")

        classwise = {
            k: v
            for k, v in self.metric_values.items()
            if k.startswith("val_metric_classwise/")
        }
        if classwise:
            lines.append("### Per-Class mAP")
            lines.append("")
            lines.append("| Class | mAP |")
            lines.append("| --- | ---: |")
            sorted_classes = sorted(classwise.items(), key=lambda x: x[1], reverse=True)
            for key, value in sorted_classes:
                class_name = key.split("/", 1)[1]
                # str.removeprefix requires Python>=3.9.
                if class_name.startswith("map_"):
                    class_name = class_name[len("map_") :]
                lines.append(f"| {class_name} | {value:.4f} |")
            lines.append("")

        # Throughput & Latency.
        lines.append("## Throughput & Latency")
        lines.append("")

        def _fmt(v: float, sig: int = 2) -> str:
            if v == 0:
                return f"{v:.2f}"
            decimals = max(2, sig - 1 - math.floor(math.log10(abs(v))))
            return f"{v:.{decimals}f}"

        def _stats_row(label: str, s: DescriptiveStatistics, scale: float = 1.0) -> str:
            return (
                f"| {label} "
                f"| {_fmt(s.min * scale)} "
                f"| {_fmt(s.max * scale)} "
                f"| {_fmt(s.mean * scale)} "
                f"| {_fmt(s.median * scale)} "
                f"| {_fmt(s.std * scale)} |"
            )

        lines.append("| | min | max | mean | median | std |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
        s = self.timing.statistics
        lines.append(_stats_row("Throughput (img/s)", s.throughput_img_s))
        lines.append(_stats_row("Throughput (batch/s)", s.throughput_batch_s))
        lines.append(_stats_row("Latency (ms/img)", s.latency_image_s, scale=1000))
        lines.append(_stats_row("Latency (ms/batch)", s.latency_batch_s, scale=1000))
        lines.append("")
        lines.append(f"**Total time**: {self.timing.total_s:.2f}s")
        lines.append("")
        lines.append(f"**Timing method**: {self.timing.method.value}")
        lines.append("")

        # Footer.
        results_path = Path(self.out) / "benchmark_results.json"
        lines.append("---")
        lines.append(f"Full report: `{results_path}`")

        return "\n".join(lines)

    def print(self) -> None:
        console = Console()
        console.print(Markdown(self.to_markdown()))


class TorchPrecision(str, Enum):
    """Precision of the Torch backend.

    - ``*-true``: weights and input in the given dtype.
    - ``*-mixed``: float32 weights and input, forward pass under autocast.
    """

    F32_TRUE = "32-true"
    F16_TRUE = "16-true"
    BF16_TRUE = "bf16-true"
    F16_MIXED = "16-mixed"
    BF16_MIXED = "bf16-mixed"

    def dtype(self) -> torch.dtype:
        """Dtype of the weights and the model input."""
        return {
            TorchPrecision.F16_TRUE: torch.float16,
            TorchPrecision.BF16_TRUE: torch.bfloat16,
        }.get(self, torch.float32)

    def autocast_dtype(self) -> torch.dtype | None:
        """Autocast dtype. None disables autocast."""
        return {
            TorchPrecision.F16_MIXED: torch.float16,
            TorchPrecision.BF16_MIXED: torch.bfloat16,
        }.get(self)


class ExportPrecision(str, Enum):
    """Precision of the ONNX, OpenVINO, and TensorRT backends."""

    F32_TRUE = "32-true"
    F16_TRUE = "16-true"
    INT8 = "int8"

    def dtype(self) -> torch.dtype:
        """Dtype of the model input."""
        return {
            ExportPrecision.F32_TRUE: torch.float32,
            ExportPrecision.F16_TRUE: torch.float16,
            ExportPrecision.INT8: torch.float32,
        }[self]

    def export_precision(self) -> Literal["fp32", "fp16", "int8"]:
        """Precision argument of the model's export methods."""
        precisions: dict[ExportPrecision, Literal["fp32", "fp16", "int8"]] = {
            ExportPrecision.F32_TRUE: "fp32",
            ExportPrecision.F16_TRUE: "fp16",
            ExportPrecision.INT8: "int8",
        }
        return precisions[self]


class ONNXProvider(str, Enum):
    CPU = "cpu"
    CUDA = "cuda"
    TENSORRT = "tensorrt"

    def execution_providers(self) -> list[str]:
        """ONNX Runtime execution providers, in priority order."""
        return {
            ONNXProvider.CPU: ["CPUExecutionProvider"],
            ONNXProvider.CUDA: ["CUDAExecutionProvider", "CPUExecutionProvider"],
            ONNXProvider.TENSORRT: [
                "TensorrtExecutionProvider",
                "CUDAExecutionProvider",
                "CPUExecutionProvider",
            ],
        }[self]

    def uses_cuda(self) -> bool:
        return self != ONNXProvider.CPU


# strict=False on the enum fields accepts their string values, e.g. "16-true".


class TorchBackendArgs(PydanticConfig):
    """Backend arguments for PyTorch inference."""

    format: Literal["torch"] = "torch"
    compile: bool = False
    precision: TorchPrecision = Field(default=TorchPrecision.F32_TRUE, strict=False)


class ONNXBackendArgs(PydanticConfig):
    """Backend arguments for ONNX inference."""

    format: Literal["onnx"] = "onnx"
    provider: ONNXProvider = Field(default=ONNXProvider.CPU, strict=False)
    precision: ExportPrecision = Field(default=ExportPrecision.F32_TRUE, strict=False)
    export_args: dict[str, Any] | None = None

    @field_validator("precision")
    @classmethod
    def _validate_precision(cls, v: ExportPrecision) -> ExportPrecision:
        return _reject_int8(v)


class OpenVINOBackendArgs(PydanticConfig):
    """Backend arguments for OpenVINO inference.

    With "32-true" the model runs in fp32. With "16-true" the weights are stored in fp16
    and OpenVINO selects the inference precision. "int8" requires ``calibration_data`` in
    ``export_args``.
    """

    format: Literal["openvino"] = "openvino"
    precision: ExportPrecision = Field(default=ExportPrecision.F32_TRUE, strict=False)
    export_args: dict[str, Any] | None = None


class TensorRTBackendArgs(PydanticConfig):
    """Backend arguments for TensorRT inference."""

    format: Literal["tensorrt"] = "tensorrt"
    precision: ExportPrecision = Field(default=ExportPrecision.F32_TRUE, strict=False)
    export_args: dict[str, Any] | None = None

    @field_validator("precision")
    @classmethod
    def _validate_precision(cls, v: ExportPrecision) -> ExportPrecision:
        return _reject_int8(v)


BenchmarkBackendArgs = Union[
    TorchBackendArgs, ONNXBackendArgs, OpenVINOBackendArgs, TensorRTBackendArgs
]


class BenchmarkObjectDetectionConfig(PydanticConfig):
    out: PathLike
    dataset_name: str
    data: Annotated[
        Union[YOLOObjectDetectionDataArgs, COCOObjectDetectionDataArgs],
        Field(discriminator="format"),
    ]
    model: TaskModel | PathLike
    batch_size: int = Field(ge=1)
    threshold: float
    warmup_steps: int
    steps: int | None = Field(ge=1)
    num_workers: int | Literal["auto"]
    overwrite: bool
    device: str | None
    backend_args: Annotated[
        BenchmarkBackendArgs,
        Field(discriminator="format"),
    ]
    sahi_args: BenchmarkSAHIArgs | None = None
    metric_args: ObjectDetectionTaskMetricArgs = Field(
        default_factory=ObjectDetectionTaskMetricArgs
    )

    model_config = ConfigDict(arbitrary_types_allowed=True)

    @field_validator("data", mode="before")
    @classmethod
    def _prepare_data(cls, v: Any) -> Any:
        # Same as train_object_detection.
        v = data_helpers.load_data_yaml_if_path(v, cls.model_fields["data"].annotation)
        v = data_helpers.set_default_data_format(v, default="yolo")
        return v


def _reject_int8(precision: ExportPrecision) -> ExportPrecision:
    if precision == ExportPrecision.INT8:
        raise ValueError("precision 'int8' is only supported by the OpenVINO backend.")
    return precision


_SIZE_SUFFIXES = {"small", "medium", "large"}


def _metric_key_to_label(key: str) -> str:
    """Derive a human-readable label from a metric key.

    Examples:
        "val_metric/map"       -> "mAP@0.5:0.95"
        "val_metric/map_50"    -> "mAP@0.50"
        "val_metric/map_small" -> "mAP (small)"
        "val_metric/mar_100"   -> "mAR@100"
        "val_metric/mar_large" -> "mAR (large)"
    """
    name = key.split("/", 1)[-1]

    if name.startswith("map"):
        prefix = "mAP"
        suffix = name[3:].lstrip("_")
    elif name.startswith("mar"):
        prefix = "mAR"
        suffix = name[3:].lstrip("_")
    else:
        return name

    if not suffix:
        return f"{prefix}@0.5:0.95"
    if suffix in _SIZE_SUFFIXES:
        return f"{prefix} ({suffix})"
    if suffix.isdigit():
        iou = int(suffix)
        if iou <= 100 and prefix == "mAP":
            return f"{prefix}@0.{iou}"
        return f"{prefix}@{iou}"
    return f"{prefix}_{suffix}"
