#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml
from pytest_mock import MockerFixture
from torch import Tensor

import lightly_train
from lightly_train._commands import benchmark_task
from lightly_train._commands.benchmark_backends import TorchBackend
from lightly_train._commands.benchmark_task import (
    TORCH_MPS_AUTOCAST_AVAILABLE,
    _create_val_dataloader,
    _get_device_info,
    _get_model_class_to_data_internal_class,
    _resolve_device,
    benchmark_object_detection,
)
from lightly_train._commands.benchmark_types import (
    BenchmarkObjectDetectionConfig,
    BenchmarkResult,
    BenchmarkSAHIArgs,
    CpuDeviceInfo,
    MpsDeviceInfo,
    ONNXBackendArgs,
    OpenVINOBackendArgs,
    TensorRTBackendArgs,
    TorchBackendArgs,
    TorchPrecision,
)
from lightly_train._data.coco_object_detection_dataset import (
    COCOObjectDetectionDataArgs,
)
from lightly_train._data.yolo_object_detection_dataset import (
    YOLOObjectDetectionDataArgs,
)
from lightly_train._export.onnx_helpers import TORCH_DIM_HINTS_AVAILABLE
from lightly_train._metrics.task_metric import TORCHMETRICS_GEQ_1_5
from lightly_train._pre_post_processing.object_detection import (
    ObjectDetectionBatchOutput,
    ObjectDetectionMetadata,
    ObjectDetectionPostprocessor,
    ObjectDetectionPrediction,
    ObjectDetectionPreprocessor,
)
from lightly_train._task_models.ltdetr_object_detection.task_model import (
    LTDETRObjectDetection,
)
from lightly_train._task_models.picodet_object_detection.task_model import (
    PicoDetObjectDetection,
)
from lightly_train._task_models.task_model import TaskModel
from lightly_train.errors import ConfigValidationError

from .. import helpers


def _create_coco_data_dict(tmp_path: Path) -> dict[str, Any]:
    """Create a COCO dataset and return the data config dict."""
    helpers.create_coco_object_detection_dataset(
        tmp_path / "dataset",
        num_files=2,
        height=128,
        width=128,
        num_classes=2,
        annotations_per_image=[
            [
                {"category_id": 0, "bbox": [10, 10, 30, 40]},
                {"category_id": 1, "bbox": [50, 50, 20, 30]},
            ],
            [
                {"category_id": 0, "bbox": [5, 5, 25, 35]},
            ],
        ],
    )
    return {
        "format": "coco",
        "train": {
            "annotations": str(tmp_path / "dataset" / "train.json"),
            "images": "train",
        },
        "val": {
            "annotations": str(tmp_path / "dataset" / "val.json"),
            "images": "val",
        },
    }


class _FakeObjectDetectionPostprocessor(ObjectDetectionPostprocessor):
    """Records the metadata it is handed and returns one fixed detection per image."""

    def __init__(self, pred_label: int = 0) -> None:
        super().__init__(
            num_top_queries=1, internal_class_to_class=torch.tensor([0, 1])
        )
        self.pred_label = pred_label
        self.last_metadata: Sequence[ObjectDetectionMetadata] | None = None

    def postprocess(  # type: ignore[override]
        self,
        raw: Any,
        metadata: Sequence[ObjectDetectionMetadata],
        threshold: float,
    ) -> list[ObjectDetectionPrediction]:
        self.last_metadata = metadata
        return [
            ObjectDetectionPrediction(
                labels=torch.tensor([self.pred_label]),
                bboxes=torch.tensor([[10.0, 10.0, 40.0, 50.0]]),
                scores=torch.tensor([0.9]),
            )
            for _ in metadata
        ]


class _FakeObjectDetectionModel(TaskModel):
    """Minimal TaskModel subclass that returns fixed predictions."""

    model_suffix = ".pt"

    def __init__(
        self, classes: dict[int, str] | None = None, pred_label: int = 0
    ) -> None:
        super().__init__(
            init_args={
                "self": self,
                "__class__": type(self),
                "image_size": (64, 64),
            },
        )
        self.classes = classes if classes is not None else {0: "class_0", 1: "class_1"}
        self.preprocessor = ObjectDetectionPreprocessor(
            image_size=(64, 64),
            image_normalize=None,
            expected_input_channels=3,
        )
        self.postprocessor = _FakeObjectDetectionPostprocessor(pred_label=pred_label)

    def forward(self, images: Tensor) -> ObjectDetectionBatchOutput:
        # The fake postprocessor ignores the outputs, they only have to be a valid
        # ObjectDetectionBatchOutput so the shared backend pipeline can carry them.
        num_rows = images.shape[0]
        return ObjectDetectionBatchOutput(
            logits=torch.zeros(num_rows, 1, 2), boxes=torch.zeros(num_rows, 1, 4)
        )


class TestValDataloader:
    def test_loads_data(self, tmp_path: Path) -> None:
        data_dict = _create_coco_data_dict(tmp_path)
        data_args = COCOObjectDetectionDataArgs.model_validate(data_dict)
        dataloader = _create_val_dataloader(
            data_args=data_args,
            batch_size=2,
            num_workers=0,
        )

        batches = list(dataloader)
        assert len(batches) == 1
        batch = batches[0]
        assert len(batch["image_path"]) == 2
        assert all(Path(p).exists() for p in batch["image_path"])

        # First image has 2 annotations.
        assert batch["bboxes"][0].shape == (2, 4)
        assert batch["classes"][0].shape == (2,)

        # Second image has 1 annotation.
        assert batch["bboxes"][1].shape == (1, 4)
        assert batch["classes"][1].shape == (1,)

    def test_respects_ignore_classes(self, tmp_path: Path) -> None:
        data_dict = _create_coco_data_dict(tmp_path)
        data_dict["ignore_classes"] = [1]
        data_args = COCOObjectDetectionDataArgs.model_validate(data_dict)
        dataloader = _create_val_dataloader(
            data_args=data_args,
            batch_size=2,
            num_workers=0,
        )

        batch = next(iter(dataloader))

        # First image: category_id=1 should be filtered, only category_id=0 remains.
        assert batch["bboxes"][0].shape == (1, 4)
        assert batch["classes"][0].tolist() == [0]

    def test_empty_annotations(self, tmp_path: Path) -> None:
        helpers.create_coco_object_detection_dataset(
            tmp_path / "dataset",
            num_files=2,
            height=128,
            width=128,
            annotations_per_image=[[], []],
        )
        data_dict = {
            "format": "coco",
            "train": {
                "annotations": str(tmp_path / "dataset" / "train.json"),
                "images": "train",
            },
            "val": {
                "annotations": str(tmp_path / "dataset" / "val.json"),
                "images": "val",
            },
        }
        data_args = COCOObjectDetectionDataArgs.model_validate(data_dict)
        dataloader = _create_val_dataloader(
            data_args=data_args,
            batch_size=2,
            num_workers=0,
        )

        batch = next(iter(dataloader))
        assert len(batch["image"]) == 2
        assert len(batch["bboxes"]) == 2
        assert len(batch["classes"]) == 2

    def test_returns_decoded_images(self, tmp_path: Path) -> None:
        data_dict = _create_coco_data_dict(tmp_path)
        data_args = COCOObjectDetectionDataArgs.model_validate(data_dict)
        dataloader = _create_val_dataloader(
            data_args=data_args,
            batch_size=2,
            num_workers=0,
        )

        batch = next(iter(dataloader))
        assert [image.shape for image in batch["image"]] == [(3, 128, 128)] * 2
        assert all(image.dtype == torch.uint8 for image in batch["image"])

    def test_keeps_partial_last_batch(self, tmp_path: Path) -> None:
        data_dict = _create_coco_data_dict(tmp_path)
        data_args = COCOObjectDetectionDataArgs.model_validate(data_dict)
        dataloader = _create_val_dataloader(
            data_args=data_args,
            batch_size=3,
            num_workers=0,
        )

        batches = list(dataloader)
        assert [len(batch["image"]) for batch in batches] == [2]


class TestBenchmarkObjectDetectionConfig:
    def test_validates_coco_data(self, tmp_path: Path) -> None:
        data_dict = _create_coco_data_dict(tmp_path)
        config = BenchmarkObjectDetectionConfig(
            out=str(tmp_path / "out"),
            dataset_name="test-coco",
            data=data_dict,  # type: ignore[arg-type]
            model=_FakeObjectDetectionModel(),
            batch_size=1,
            threshold=0.0,
            warmup_steps=0,
            steps=None,
            num_workers="auto",
            overwrite=False,
            device=None,
            backend_args=TorchBackendArgs(),
        )
        assert isinstance(config.data, COCOObjectDetectionDataArgs)

    def test_rejects_extra_fields(self, tmp_path: Path) -> None:
        data_dict = _create_coco_data_dict(tmp_path)
        with pytest.raises(Exception):
            BenchmarkObjectDetectionConfig(
                out=str(tmp_path / "out"),
                dataset_name="test-coco",
                data=data_dict,  # type: ignore[arg-type]
                model=_FakeObjectDetectionModel(),
                batch_size=1,
                threshold=0.0,
                warmup_steps=0,
                steps=None,
                num_workers="auto",
                overwrite=False,
                device=None,
                backend_args=TorchBackendArgs(),
                unknown_field="value",  # type: ignore[call-arg]
            )

    def test_defaults_format_to_yolo(self, tmp_path: Path) -> None:
        # A data dict without an explicit "format" defaults to "yolo", matching
        # train_object_detection.
        config = BenchmarkObjectDetectionConfig(
            out=str(tmp_path / "out"),
            dataset_name="test-yolo",
            data={  # type: ignore[arg-type]
                "path": str(tmp_path),
                "train": "images/train",
                "val": "images/val",
                "names": {0: "class_a"},
            },
            model=_FakeObjectDetectionModel(),
            batch_size=1,
            threshold=0.0,
            warmup_steps=0,
            steps=None,
            num_workers="auto",
            overwrite=False,
            device=None,
            backend_args=TorchBackendArgs(),
        )
        assert isinstance(config.data, YOLOObjectDetectionDataArgs)
        assert config.data.format == "yolo"

    def test_loads_data_from_yaml_path(self, tmp_path: Path) -> None:
        # A path to a YAML file is loaded automatically and unknown keys are ignored.
        yaml_path = tmp_path / "data.yaml"
        with yaml_path.open("w") as file:
            yaml.safe_dump(
                {
                    "path": str(tmp_path),
                    "train": "images/train",
                    "val": "images/val",
                    "names": {0: "class_a"},
                    "unknown_key": "ignored",
                },
                file,
            )
        config = BenchmarkObjectDetectionConfig(
            out=str(tmp_path / "out"),
            dataset_name="test-yaml",
            data=str(yaml_path),  # type: ignore[arg-type]
            model=_FakeObjectDetectionModel(),
            batch_size=1,
            threshold=0.0,
            warmup_steps=0,
            steps=None,
            num_workers="auto",
            overwrite=False,
            device=None,
            backend_args=TorchBackendArgs(),
        )
        assert isinstance(config.data, YOLOObjectDetectionDataArgs)
        assert config.data.format == "yolo"
        assert config.data.names == {0: "class_a"}


class TestGetModelClassToDataInternalClass:
    def test_same_class_ids(self) -> None:
        table = _get_model_class_to_data_internal_class(
            model_classes={1: "cat", 2: "dog"},
            data_classes={1: "cat", 2: "dog"},
        )
        torch.testing.assert_close(table, torch.tensor([-1, 0, 1]))

    def test_matches_by_name_across_different_ids(self) -> None:
        # COCO checkpoints use ids 0..79, COCO annotation files use 1..90.
        table = _get_model_class_to_data_internal_class(
            model_classes={0: "person", 1: "bicycle", 2: "car"},
            data_classes={1: "person", 2: "bicycle", 3: "car"},
        )
        torch.testing.assert_close(table, torch.tensor([0, 1, 2]))

    def test_model_class_not_in_data(self) -> None:
        table = _get_model_class_to_data_internal_class(
            model_classes={0: "cat", 1: "dog"},
            data_classes={5: "dog"},
        )
        torch.testing.assert_close(table, torch.tensor([-1, 0]))

    def test_duplicate_data_class_names(self) -> None:
        with pytest.raises(ValueError, match="'object'"):
            _get_model_class_to_data_internal_class(
                model_classes={0: "object"},
                data_classes={10: "object", 20: "object"},
            )

    def test_data_class_not_in_model(self) -> None:
        with pytest.raises(ValueError, match="'bird'"):
            _get_model_class_to_data_internal_class(
                model_classes={0: "cat"},
                data_classes={0: "cat", 1: "bird"},
            )


@pytest.mark.parametrize(
    "device, precision",
    [
        ("cpu", TorchPrecision.F32_TRUE),
        ("cpu", TorchPrecision.BF16_TRUE),
        ("cpu", TorchPrecision.BF16_MIXED),
        pytest.param(
            "mps",
            TorchPrecision.F16_MIXED,
            marks=pytest.mark.requires(TORCH_MPS_AUTOCAST_AVAILABLE),
        ),
        ("mps", TorchPrecision.F16_TRUE),
        ("cuda", TorchPrecision.F16_MIXED),
    ],
)
def test_resolve_device(device: str, precision: TorchPrecision) -> None:
    resolved = _resolve_device(
        device=device, backend_args=TorchBackendArgs(precision=precision)
    )

    assert resolved == torch.device(device)


@pytest.mark.parametrize(
    "precision", [TorchPrecision.F16_TRUE, TorchPrecision.F16_MIXED]
)
def test_resolve_device__fp16_on_cpu(precision: TorchPrecision) -> None:
    with pytest.raises(ValueError, match="requires a CUDA"):
        _resolve_device(
            device="cpu", backend_args=TorchBackendArgs(precision=precision)
        )


def test_resolve_device__fp16_mixed_on_mps_without_autocast(
    mocker: MockerFixture,
) -> None:
    mocker.patch.object(benchmark_task, "TORCH_MPS_AUTOCAST_AVAILABLE", False)

    with pytest.raises(ValueError, match="MPS device with torch>=2.5"):
        _resolve_device(
            device="mps",
            backend_args=TorchBackendArgs(precision=TorchPrecision.F16_MIXED),
        )


def test_resolve_device__fp16_true_on_mps_without_autocast(
    mocker: MockerFixture,
) -> None:
    mocker.patch.object(benchmark_task, "TORCH_MPS_AUTOCAST_AVAILABLE", False)

    resolved = _resolve_device(
        device="mps", backend_args=TorchBackendArgs(precision=TorchPrecision.F16_TRUE)
    )

    assert resolved == torch.device("mps")


def test_resolve_device__bf16_mixed_on_mps(mocker: MockerFixture) -> None:
    mocker.patch.object(benchmark_task, "TORCH_MPS_AUTOCAST_BF16_AVAILABLE", True)

    resolved = _resolve_device(
        device="mps",
        backend_args=TorchBackendArgs(precision=TorchPrecision.BF16_MIXED),
    )

    assert resolved == torch.device("mps")


def test_resolve_device__bf16_mixed_on_mps_without_autocast(
    mocker: MockerFixture,
) -> None:
    mocker.patch.object(benchmark_task, "TORCH_MPS_AUTOCAST_BF16_AVAILABLE", False)

    with pytest.raises(ValueError, match="MPS device with torch>=2.6"):
        _resolve_device(
            device="mps",
            backend_args=TorchBackendArgs(precision=TorchPrecision.BF16_MIXED),
        )


def test_resolve_device__tensorrt_on_cpu() -> None:
    with pytest.raises(ValueError, match="requires a CUDA device"):
        _resolve_device(device="cpu", backend_args=TensorRTBackendArgs())


def test_resolve_device__openvino() -> None:
    assert _resolve_device(
        device=None, backend_args=OpenVINOBackendArgs()
    ) == torch.device("cpu")
    with pytest.raises(ValueError, match="requires the CPU device"):
        _resolve_device(device="cuda", backend_args=OpenVINOBackendArgs())


def test_resolve_device__auto_fp16_mixed(mocker: MockerFixture) -> None:
    mocker.patch.object(benchmark_task, "TORCH_MPS_AUTOCAST_AVAILABLE", True)
    mocker.patch("torch.cuda.is_available", return_value=False)
    mocker.patch("torch.backends.mps.is_available", return_value=True)

    resolved = _resolve_device(
        device=None, backend_args=TorchBackendArgs(precision=TorchPrecision.F16_MIXED)
    )

    assert resolved == torch.device("mps")


def test_resolve_device__auto_fp16_mixed_unavailable(mocker: MockerFixture) -> None:
    mocker.patch("torch.cuda.is_available", return_value=False)
    mocker.patch("torch.backends.mps.is_available", return_value=False)

    with pytest.raises(ValueError, match="No supported device is available"):
        _resolve_device(
            device=None,
            backend_args=TorchBackendArgs(precision=TorchPrecision.F16_MIXED),
        )


def test_resolve_device__auto_fp16_mixed_without_mps_autocast(
    mocker: MockerFixture,
) -> None:
    mocker.patch.object(benchmark_task, "TORCH_MPS_AUTOCAST_AVAILABLE", False)
    mocker.patch("torch.cuda.is_available", return_value=False)
    mocker.patch("torch.backends.mps.is_available", return_value=True)

    with pytest.raises(ValueError, match="No supported device is available"):
        _resolve_device(
            device=None,
            backend_args=TorchBackendArgs(precision=TorchPrecision.F16_MIXED),
        )


@pytest.mark.parametrize("mps_autocast_available", [True, False])
def test_resolve_device__auto_bf16_mixed(
    mps_autocast_available: bool, mocker: MockerFixture
) -> None:
    mocker.patch.object(
        benchmark_task, "TORCH_MPS_AUTOCAST_BF16_AVAILABLE", mps_autocast_available
    )
    mocker.patch("torch.cuda.is_available", return_value=False)

    resolved = _resolve_device(
        device=None, backend_args=TorchBackendArgs(precision=TorchPrecision.BF16_MIXED)
    )

    assert resolved == torch.device("cpu")


@pytest.mark.parametrize(
    "device, expected_type",
    [("cpu", CpuDeviceInfo), ("mps", MpsDeviceInfo)],
)
def test_get_device_info(device: str, expected_type: type) -> None:
    device_info = _get_device_info(device=torch.device(device))

    assert isinstance(device_info, expected_type)
    assert device_info.device_type == device


class TestBenchmarkObjectDetectionE2E:
    def test_benchmark_with_fake_model(self, tmp_path: Path) -> None:
        data_dict = _create_coco_data_dict(tmp_path)
        model = _FakeObjectDetectionModel()

        result = benchmark_object_detection(
            out=str(tmp_path / "out"),
            dataset_name="test-coco",
            data=data_dict,
            model=model,
            batch_size=2,
            overwrite=True,
        )

        assert isinstance(result, BenchmarkResult)
        assert result.model_name is None
        assert result.model_class == "_FakeObjectDetectionModel"
        assert result.backend_args.format == "torch"
        assert result.dataset_name == "test-coco"
        assert result.num_images == 2
        assert result.batch_size == 2
        assert result.warmup_steps == 0
        assert result.steps is None
        assert "val_metric/map" in result.metric_values
        assert isinstance(result.metric_values["val_metric/map"], float)
        assert result.sahi_args is None
        assert model.postprocessor.last_metadata == [
            ObjectDetectionMetadata(orig_h=128, orig_w=128),
            ObjectDetectionMetadata(orig_h=128, orig_w=128),
        ]

        # Check inference timing.
        timing = result.timing
        assert timing.method == (
            "cuda_event" if torch.cuda.is_available() else "wall_clock"
        )
        assert isinstance(timing.batch_times_s, list)
        assert all(t > 0 for t in timing.batch_times_s)
        assert timing.total_s > 0
        assert timing.statistics.latency_image_s.mean > 0

        # Check latency and throughput statistics.
        stats = timing.statistics
        assert stats.latency_batch_s.mean > 0
        assert stats.latency_batch_s.min > 0
        assert stats.latency_image_s.mean > 0
        assert stats.latency_image_s.min > 0
        assert stats.throughput_img_s.mean > 0
        assert stats.throughput_batch_s.mean > 0

        # Check results file was saved.
        results_path = tmp_path / "out" / "benchmark_results.json"
        assert results_path.exists()
        saved = json.loads(results_path.read_text())
        assert "metric_values" in saved
        assert "val_metric/map" in saved["metric_values"]
        assert "timing" in saved
        assert "batch_times_s" in saved["timing"]
        assert "statistics" in saved["timing"]
        assert "latency_batch_s" in saved["timing"]["statistics"]
        assert "throughput_img_s" in saved["timing"]["statistics"]

        # Check markdown summary was saved.
        summary_path = tmp_path / "out" / "benchmark_summary.md"
        assert summary_path.exists()
        summary = summary_path.read_text()
        assert "# Benchmark Report" in summary
        assert "mAP" in summary

    def test_benchmark_with_class_ids_starting_at_one(self, tmp_path: Path) -> None:
        helpers.create_coco_object_detection_dataset(
            tmp_path / "dataset",
            num_files=2,
            height=128,
            width=128,
            classes={1: "cat", 2: "dog"},
            annotations_per_image=[
                [{"category_id": 1, "bbox": [10, 10, 30, 40]}],
                [{"category_id": 1, "bbox": [10, 10, 30, 40]}],
            ],
        )
        data_dict = {
            "format": "coco",
            "train": {
                "annotations": str(tmp_path / "dataset" / "train.json"),
                "images": "train",
            },
            "val": {
                "annotations": str(tmp_path / "dataset" / "val.json"),
                "images": "val",
            },
        }
        # The model predicts "cat" with its own class id 1. The dataset maps
        # "cat" to internal class id 0.
        model = _FakeObjectDetectionModel(classes={1: "cat", 2: "dog"}, pred_label=1)

        result = benchmark_object_detection(
            out=str(tmp_path / "out"),
            dataset_name="test-coco",
            data=data_dict,
            model=model,
            batch_size=2,
            overwrite=True,
        )

        assert result.metric_values["val_metric/map"] == pytest.approx(1.0)

    def test_benchmark_with_yaml_resolves_paths_relative_to_yaml(
        self, tmp_path: Path
    ) -> None:
        helpers.create_coco_object_detection_dataset(
            tmp_path / "dataset",
            num_files=2,
            height=128,
            width=128,
            num_classes=2,
            annotations_per_image=[
                [{"category_id": 0, "bbox": [10, 10, 30, 40]}],
                [{"category_id": 1, "bbox": [5, 5, 25, 35]}],
            ],
        )
        config_dir = tmp_path / "configs"
        config_dir.mkdir()
        data_yaml = config_dir / "data.yaml"
        with data_yaml.open("w") as file:
            yaml.safe_dump(
                {
                    "format": "coco",
                    "train": {
                        "annotations": "../dataset/train.json",
                        "images": "train",
                    },
                    "val": {
                        "annotations": "../dataset/val.json",
                        "images": "val",
                    },
                },
                file,
            )

        result = benchmark_object_detection(
            out=str(tmp_path / "out"),
            dataset_name="test-coco-yaml",
            data=data_yaml,
            model=_FakeObjectDetectionModel(),
            batch_size=2,
            overwrite=True,
        )

        assert result.num_images == 2

    def test_output_dir_not_empty_raises(self, tmp_path: Path) -> None:
        data_dict = _create_coco_data_dict(tmp_path)
        out_dir = tmp_path / "out"
        out_dir.mkdir()
        (out_dir / "existing_file.txt").write_text("content")

        with pytest.raises(ValueError, match="not empty"):
            benchmark_object_detection(
                out=str(out_dir),
                dataset_name="test-coco",
                data=data_dict,
                model=_FakeObjectDetectionModel(),
            )

    def test_overwrite_allows_non_empty_dir(self, tmp_path: Path) -> None:
        data_dict = _create_coco_data_dict(tmp_path)
        out_dir = tmp_path / "out"
        out_dir.mkdir()
        (out_dir / "existing_file.txt").write_text("content")

        result = benchmark_object_detection(
            out=str(out_dir),
            dataset_name="test-coco",
            data=data_dict,
            model=_FakeObjectDetectionModel(),
            batch_size=2,
            overwrite=True,
        )
        assert "val_metric/map" in result.metric_values

    def test_benchmark_with_warmup(self, tmp_path: Path) -> None:
        data_dict = _create_coco_data_dict(tmp_path)
        model = _FakeObjectDetectionModel()

        result = benchmark_object_detection(
            out=str(tmp_path / "out"),
            dataset_name="test-coco",
            data=data_dict,
            model=model,
            batch_size=2,
            warmup_steps=1,
            overwrite=True,
        )

        assert result.warmup_steps == 1
        assert "val_metric/map" in result.metric_values
        assert result.timing.total_s > 0

    def test_benchmark_with_sahi(self, tmp_path: Path) -> None:
        data_dict = _create_coco_data_dict(tmp_path)
        model = _FakeObjectDetectionModel()

        result = benchmark_object_detection(
            out=str(tmp_path / "out"),
            dataset_name="test-coco",
            data=data_dict,
            model=model,
            batch_size=2,
            threshold=0.5,
            sahi_args={"overlap": 0.2},
            overwrite=True,
        )

        assert result.sahi_args == BenchmarkSAHIArgs(overlap=0.2)
        # One prediction per input image, not per tile.
        assert result.num_images == 2
        metadata = model.postprocessor.last_metadata
        assert metadata is not None
        assert len(metadata) == 2
        assert all(item.tiling is not None for item in metadata)
        assert "val_metric/map" in result.metric_values

        # A tiled report must not be mistaken for an untiled one.
        summary = (tmp_path / "out" / "benchmark_summary.md").read_text()
        assert "**SAHI**: overlap 0.2" in summary

    def test_benchmark_with_partial_last_batch(self, tmp_path: Path) -> None:
        helpers.create_coco_object_detection_dataset(
            tmp_path / "dataset",
            num_files=3,
            annotations_per_image=[
                [{"category_id": 0, "bbox": [10, 10, 30, 40]}],
                [{"category_id": 0, "bbox": [10, 10, 30, 40]}],
                [{"category_id": 0, "bbox": [10, 10, 30, 40]}],
            ],
        )
        data_dict = {
            "format": "coco",
            "train": {
                "annotations": str(tmp_path / "dataset" / "train.json"),
                "images": "train",
            },
            "val": {
                "annotations": str(tmp_path / "dataset" / "val.json"),
                "images": "val",
            },
        }
        model = _FakeObjectDetectionModel()

        result = benchmark_object_detection(
            out=str(tmp_path / "out"),
            dataset_name="test-coco",
            data=data_dict,
            model=model,
            batch_size=2,
            overwrite=True,
        )

        # All images are evaluated, only the full batch is timed.
        assert result.num_images == 3
        assert len(result.timing.batch_times_s) == 1
        assert model.postprocessor.last_metadata is not None
        assert len(model.postprocessor.last_metadata) == 1

    def test_benchmark_with_batch_size_above_dataset_size(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="Not enough images"):
            benchmark_object_detection(
                out=str(tmp_path / "out"),
                dataset_name="test-coco",
                data=_create_coco_data_dict(tmp_path),
                model=_FakeObjectDetectionModel(),
                batch_size=3,
                overwrite=True,
            )

    @pytest.mark.requires(TORCHMETRICS_GEQ_1_5)
    def test_benchmark_with_classwise_metrics(self, tmp_path: Path) -> None:
        result = benchmark_object_detection(
            out=str(tmp_path / "out"),
            dataset_name="test-coco",
            data=_create_coco_data_dict(tmp_path),
            model=_FakeObjectDetectionModel(),
            batch_size=2,
            metric_args={"classwise": True},
            overwrite=True,
        )

        assert result.metric_args.classwise
        assert any(
            key.startswith("val_metric_classwise/") for key in result.metric_values
        )
        summary = (tmp_path / "out" / "benchmark_summary.md").read_text()
        assert "Per-Class mAP" in summary

    def test_benchmark_with_invalid_sahi_overlap(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigValidationError, match="sahi_args.overlap"):
            benchmark_object_detection(
                out=str(tmp_path / "out"),
                dataset_name="test-coco",
                data=_create_coco_data_dict(tmp_path),
                model=_FakeObjectDetectionModel(),
                batch_size=2,
                sahi_args={"overlap": 1.0},
                overwrite=True,
            )

    @pytest.mark.requires("openvino", TORCH_DIM_HINTS_AVAILABLE)
    @pytest.mark.parametrize(
        "precision, export_args",
        [
            ("32-true", None),
            pytest.param(
                "16-true",
                None,
                # run=False because the crash kills the pytest process.
                marks=pytest.mark.xfail(
                    sys.platform.startswith("win"),
                    reason="OpenVINO crashes with an illegal instruction on some CPUs.",
                    run=False,
                ),
            ),
            ("32-true", {"dynamic_batch_size": False}),
            pytest.param(
                "int8",
                None,
                marks=[
                    pytest.mark.requires("nncf"),
                    # run=False because the crash kills the pytest process.
                    pytest.mark.xfail(
                        sys.platform.startswith(("win", "linux")),
                        reason=(
                            "OpenVINO crashes with an illegal instruction on some "
                            "Windows CPUs and sometimes segfaults on Linux."
                        ),
                        run=False,
                    ),
                ],
            ),
        ],
    )
    def test_benchmark_with_openvino(
        self, tmp_path: Path, precision: str, export_args: dict[str, Any] | None
    ) -> None:
        data = _create_coco_data_dict(tmp_path)
        if precision == "int8":
            export_args = {"calibration_data": str(tmp_path / "dataset" / "train")}

        result = benchmark_object_detection(
            out=tmp_path / "out",
            dataset_name="test-coco",
            data=data,
            model=PicoDetObjectDetection(
                model_name="picodet/s-416",
                image_size=(128, 128),
                num_classes=2,
                classes={0: "class_0", 1: "class_1"},
                load_weights=False,
            ),
            batch_size=1,
            backend_args={
                "format": "openvino",
                "precision": precision,
                "export_args": export_args,
            },
        )

        assert (tmp_path / "out" / "model.xml").is_file()
        assert isinstance(result.device_info, CpuDeviceInfo)
        assert result.num_images == result.dataset_size

    def test_benchmark_accessible_from_lightly_train(self) -> None:
        assert hasattr(lightly_train, "benchmark_object_detection")


def _benchmark_with_sahi(tmp_path: Path, backend_args: Any) -> BenchmarkResult:
    return benchmark_object_detection(
        out=str(tmp_path / "out"),
        dataset_name="test-coco",
        data=_create_coco_data_dict(tmp_path),
        model=_FakeObjectDetectionModel(),
        batch_size=2,
        sahi_args={},
        backend_args=backend_args,
        overwrite=True,
    )


def test__validate_sahi_backend__onnx_static_batch_size(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="dynamic batch dimension"):
        _benchmark_with_sahi(
            tmp_path, ONNXBackendArgs(export_args={"dynamic_batch_size": False})
        )


def test__validate_sahi_backend__openvino_static_batch_size(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="dynamic batch dimension"):
        _benchmark_with_sahi(
            tmp_path, OpenVINOBackendArgs(export_args={"dynamic_batch_size": False})
        )


def test__validate_sahi_backend__tensorrt_static_batch_size(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="dynamic batch dimension"):
        _benchmark_with_sahi(
            tmp_path,
            TensorRTBackendArgs(
                export_args={"onnx_args": {"dynamic_batch_size": False}}
            ),
        )


def test__validate_sahi_backend__tensorrt_without_max_batchsize(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="max_batchsize"):
        _benchmark_with_sahi(tmp_path, TensorRTBackendArgs())


def _ltdetr_model() -> LTDETRObjectDetection:
    return LTDETRObjectDetection(
        model_name="dinov3/vitt16-notpretrained-ltdetr",
        classes={0: "class_0", 1: "class_1"},
        image_size=(256, 256),
        load_weights=False,
    )


def test__create_val_dataloader__matches_predict(tmp_path: Path) -> None:
    data_args = COCOObjectDetectionDataArgs.model_validate(
        _create_coco_data_dict(tmp_path)
    )
    model = _ltdetr_model()
    dataloader = _create_val_dataloader(
        data_args=data_args, batch_size=1, num_workers=0
    )
    backend = TorchBackend(
        model=model,
        backend_args=TorchBackendArgs(),
        device=torch.device("cpu"),
        preprocessor=model.preprocessor,
        postprocessor=model.postprocessor,
        threshold=0.0,
    )

    num_compared = 0
    with torch.no_grad():
        for batch in dataloader:
            predictions, _ = backend.run_batch(batch=batch)
            expected = model.predict(batch["image_path"][0], threshold=0.0)

            torch.testing.assert_close(predictions[0].bboxes, expected.bboxes)
            torch.testing.assert_close(predictions[0].scores, expected.scores)
            torch.testing.assert_close(predictions[0].labels, expected.labels)
            num_compared += 1

    assert num_compared > 0


def test__create_val_dataloader__sahi_matches_predict_sahi(tmp_path: Path) -> None:
    sahi_args = BenchmarkSAHIArgs()
    data_args = COCOObjectDetectionDataArgs.model_validate(
        _create_coco_data_dict(tmp_path)
    )
    model = _ltdetr_model()
    dataloader = _create_val_dataloader(
        data_args=data_args, batch_size=1, num_workers=0
    )
    backend = TorchBackend(
        model=model,
        backend_args=TorchBackendArgs(),
        device=torch.device("cpu"),
        preprocessor=model.preprocessor,
        postprocessor=model.postprocessor,
        threshold=0.5,
        sahi_config=sahi_args.to_sahi_config(),
    )

    num_compared = 0
    with torch.no_grad():
        for batch in dataloader:
            predictions, _ = backend.run_batch(batch=batch)
            expected = model.predict_sahi(
                batch["image_path"][0],
                threshold=0.5,
                overlap=sahi_args.overlap,
                nms_iou_threshold=sahi_args.nms_iou_threshold,
                global_local_iou_threshold=sahi_args.global_local_iou_threshold,
            )

            torch.testing.assert_close(predictions[0].bboxes, expected.bboxes)
            torch.testing.assert_close(predictions[0].scores, expected.scores)
            torch.testing.assert_close(predictions[0].labels, expected.labels)
            num_compared += 1

    assert num_compared > 0
