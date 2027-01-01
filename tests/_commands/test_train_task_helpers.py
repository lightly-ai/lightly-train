#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal, cast

import numpy as np
import pytest
import torch
from lightning_fabric import Fabric
from lightning_fabric.accelerators.accelerator import Accelerator
from lightning_fabric.accelerators.cpu import CPUAccelerator
from lightning_fabric.accelerators.cuda import CUDAAccelerator
from lightning_fabric.connector import _PRECISION_INPUT  # type: ignore[attr-defined]
from pytest import LogCaptureFixture
from pytest_mock import MockerFixture
from pytorch_lightning.accelerators.cuda import (
    CUDAAccelerator as PytorchLightningCUDAAccelerator,
)
from torch.nn import BatchNorm1d, BatchNorm2d, Conv2d, Sequential, SyncBatchNorm
from torch.utils.data import (
    DistributedSampler,
    RandomSampler,
    Sampler,
    SequentialSampler,
    TensorDataset,
    WeightedRandomSampler,
)

import lightly_train
from lightly_train._commands.train_task_helpers import (
    BestAggregatedMetricValues,
    TrainBatchInfo,
    add_timer_logs,
    convert_sync_batchnorm,
    disable_persistent_workers_for_step_aware_transforms,
    get_best_metrics,
    get_precision,
    get_train_batch_info,
    get_train_dataloader,
    get_train_model_args,
    get_train_model_cls,
    get_transform_args,
    load_checkpoint,
    log_step,
    raise_if_auto_precision_differs,
    resume_from_checkpoint,
)
from lightly_train._data.task_dataset import TaskDataset
from lightly_train._data.yolo_object_detection_dataset import (
    YOLOObjectDetectionDataArgs,
)
from lightly_train._metrics.task_metric import AggregatedMetricValues, TaskMetricArgs
from lightly_train._task_models.ltdetr_keypoint_detection.train_model import (
    LTDETRKeypointDetectionTrain,
)
from lightly_train._task_models.ltdetr_keypoint_detection.transforms import (
    LTDETRKeypointDetectionTrainTransformArgs,
)
from lightly_train._task_models.ltdetr_object_detection.train_model import (
    DINOv2LTDETRObjectDetectionTrainArgsV2,
    LTDETRObjectDetectionTrain,
    LTDETRObjectDetectionTrainArgs,
)
from lightly_train._task_models.ltdetr_object_detection.transforms import (
    DINOv2LTDETRObjectDetectionTrainTransformArgsV2,
    DINOv2LTDETRObjectDetectionTrainTransformV2,
    DINOv2LTDETRObjectDetectionValTransformV2,
    LTDETRObjectDetectionTrainTransform,
    LTDETRObjectDetectionTrainTransformArgs,
    LTDETRObjectDetectionValTransform,
)
from lightly_train._task_models.picodet_object_detection.transforms import (
    PicoDetObjectDetectionTrainTransformArgs,
)
from lightly_train._train_task_state import TrainTaskState
from lightly_train._training_step_timer import TimerAggregateMetrics
from lightly_train._transforms.ltdetr_transforms.object_detection import (
    LTDETRObjectDetectionCollateFunction,
    LTDETRObjectDetectionTransform,
)
from lightly_train.errors import LightlyTrainError


def _mock_gpus(mocker: MockerFixture, majors: list[int], hip: str | None) -> None:
    """Mocks one GPU for every major compute capability in majors."""
    mocker.patch(
        "lightning_fabric.accelerators.cuda.num_cuda_devices",
        return_value=len(majors),
    )
    mocker.patch(
        "torch.cuda.get_device_properties",
        side_effect=lambda device: SimpleNamespace(major=majors[device]),
    )
    mocker.patch("torch.version.hip", hip)


@pytest.mark.parametrize(
    ("majors", "accelerator", "devices", "expected"),
    [
        # No GPU.
        ([], "auto", "auto", "32-true"),
        ([], "cpu", 2, "32-true"),
        ([], "mps", 1, "32-true"),
        # One GPU with bfloat16.
        ([8], "auto", "auto", "bf16-mixed"),
        ([8], "gpu", 1, "bf16-mixed"),
        ([9], "cuda", "1", "bf16-mixed"),
        ([8], "cuda", -1, "bf16-mixed"),
        ([8], CUDAAccelerator(), [0], "bf16-mixed"),
        # One GPU that emulates bfloat16.
        ([7], "auto", "auto", "32-true"),
        # The GPU is not used.
        ([8], "cpu", 1, "32-true"),
        ([8], CPUAccelerator(), 1, "32-true"),
        # Only the selected GPUs count.
        ([8, 7], "auto", "auto", "32-true"),
        ([8, 7], "auto", 2, "32-true"),
        ([8, 7], "auto", 1, "bf16-mixed"),
        ([8, 7], "auto", [1], "32-true"),
        ([8, 7], "auto", "0,", "bf16-mixed"),
        ([8, 7], "auto", "0,1", "32-true"),
        ([7, 8], "auto", [1], "bf16-mixed"),
        ([8, 8], PytorchLightningCUDAAccelerator(), [0, 1], "bf16-mixed"),
    ],
)
def test_get_precision__auto(
    mocker: MockerFixture,
    majors: list[int],
    accelerator: str | Accelerator,
    devices: int | str | list[int],
    expected: str,
) -> None:
    _mock_gpus(mocker, majors=majors, hip=None)
    assert (
        get_precision(precision="auto", accelerator=accelerator, devices=devices)
        == expected
    )


def test_get_precision__auto_notebook(mocker: MockerFixture) -> None:
    # Fabric uses only the first GPU for devices="auto" in notebooks.
    _mock_gpus(mocker, majors=[8, 7], hip=None)
    mocker.patch("lightly_train._commands.train_task_helpers._IS_INTERACTIVE", True)
    assert (
        get_precision(precision="auto", accelerator="auto", devices="auto")
        == "bf16-mixed"
    )
    assert get_precision(precision="auto", accelerator="auto", devices=2) == "32-true"


def test_get_precision__auto_torchrun_one_visible_gpu(mocker: MockerFixture) -> None:
    # Every process sees one GPU but the training uses more.
    _mock_gpus(mocker, majors=[8], hip=None)
    mocker.patch("torch.distributed.is_torchelastic_launched", return_value=True)
    assert (
        get_precision(precision="auto", accelerator="auto", devices=4) == "bf16-mixed"
    )


def test_get_precision__auto_amd_gpu(mocker: MockerFixture) -> None:
    # The compute capability of AMD GPUs has another meaning.
    _mock_gpus(mocker, majors=[0], hip="6.1")
    assert (
        get_precision(precision="auto", accelerator="auto", devices="auto")
        == "bf16-mixed"
    )


def test_raise_if_auto_precision_differs(mocker: MockerFixture) -> None:
    fabric = Fabric(accelerator="cpu", devices=1)
    raise_if_auto_precision_differs(fabric=fabric, precision="bf16-mixed")

    mocker.patch.object(fabric, "all_gather", return_value=torch.tensor([1, 1]))
    raise_if_auto_precision_differs(fabric=fabric, precision="bf16-mixed")

    mocker.patch.object(fabric, "all_gather", return_value=torch.tensor([1, 0]))
    with pytest.raises(LightlyTrainError, match="on all nodes"):
        raise_if_auto_precision_differs(fabric=fabric, precision="bf16-mixed")


@pytest.mark.parametrize("precision", ["bf16-mixed", "16-mixed", "32-true", 32])
@pytest.mark.parametrize("majors", [[7], [8]])
def test_get_precision__set(
    mocker: MockerFixture, majors: list[int], precision: _PRECISION_INPUT
) -> None:
    _mock_gpus(mocker, majors=majors, hip=None)
    assert (
        get_precision(precision=precision, accelerator="auto", devices="auto")
        == precision
    )


@pytest.mark.parametrize(
    ("model", "task", "checkpoint_model_name"),
    [
        (
            "dinov2/vits14-noreg-ltdetr-coco",
            "object_detection",
            "dinov2/vits14-noreg-ltdetr",
        ),
        ("ltdetrv2-s-coco", "object_detection", "edgecrafter/ecvitt-ltdetr"),
        (
            "dinov3/vits16-eomt-coco",
            "semantic_segmentation",
            "dinov3/vits16-eomt",
        ),
    ],
)
def test_load_checkpoint__downloadable_supported_alias_loads_checkpoint(
    mocker: MockerFixture,
    tmp_path: Path,
    model: str,
    task: str,
    checkpoint_model_name: str,
) -> None:
    checkpoint_path = tmp_path / "model.pt"
    checkpoint_path.touch()
    train_model_state_dict = {"model.weight": "pretrained"}
    checkpoint_dict = {
        "train_model": train_model_state_dict,
        "model_class_path": "package.TaskModel",
        "model_init_args": {"model_name": checkpoint_model_name},
    }
    fabric = mocker.MagicMock()
    fabric.load.return_value = checkpoint_dict
    download_checkpoint = mocker.patch(
        "lightly_train._commands.train_task_helpers.task_model_helpers.download_checkpoint",
        return_value=checkpoint_path,
    )

    checkpoint, resolved_path, resolved_model, model_init_args = load_checkpoint(
        fabric=fabric,
        out_dir=tmp_path / "out",
        resume_interrupted=False,
        model=model,
        checkpoint=None,
        task=task,
    )

    download_checkpoint.assert_called_once_with(checkpoint=model)
    fabric.load.assert_called_once_with(path=checkpoint_path)
    assert resolved_path == checkpoint_path
    assert resolved_model == checkpoint_model_name
    assert model_init_args == checkpoint_dict["model_init_args"]
    assert checkpoint == {
        "train_model_state_dict": train_model_state_dict,
        "model_class_path": "package.TaskModel",
        "model_init_args": checkpoint_dict["model_init_args"],
    }


def test_load_checkpoint__supported_architecture_does_not_load_checkpoint(
    mocker: MockerFixture, tmp_path: Path
) -> None:
    fabric = mocker.MagicMock()
    download_checkpoint = mocker.patch(
        "lightly_train._commands.train_task_helpers.task_model_helpers.download_checkpoint"
    )

    result = load_checkpoint(
        fabric=fabric,
        out_dir=tmp_path / "out",
        resume_interrupted=False,
        model="ltdetrv2-s",
        checkpoint=None,
        task="object_detection",
    )

    assert result == (None, None, "ltdetrv2-s", None)
    download_checkpoint.assert_not_called()
    fabric.load.assert_not_called()


def test_load_checkpoint__local_model_path_loads_checkpoint(
    mocker: MockerFixture, tmp_path: Path
) -> None:
    model_path = tmp_path / "model.pt"
    model_path.touch()
    checkpoint_dict = {
        "train_model": {"model.weight": "pretrained"},
        "model_class_path": "package.TaskModel",
        "model_init_args": {"model_name": "ltdetrv2-s"},
    }
    fabric = mocker.MagicMock()
    fabric.load.return_value = checkpoint_dict
    download_checkpoint = mocker.patch(
        "lightly_train._commands.train_task_helpers.task_model_helpers.download_checkpoint",
        return_value=model_path,
    )

    checkpoint, resolved_path, resolved_model, model_init_args = load_checkpoint(
        fabric=fabric,
        out_dir=tmp_path / "out",
        resume_interrupted=False,
        model=str(model_path),
        checkpoint=None,
        task="object_detection",
    )

    download_checkpoint.assert_called_once_with(checkpoint=str(model_path))
    fabric.load.assert_called_once_with(path=model_path)
    assert resolved_path == model_path
    assert resolved_model == "ltdetrv2-s"
    assert model_init_args == checkpoint_dict["model_init_args"]
    assert checkpoint is not None
    assert checkpoint["train_model_state_dict"] == checkpoint_dict["train_model"]


def test_load_checkpoint__explicit_checkpoint_overrides_downloadable_model(
    mocker: MockerFixture, tmp_path: Path
) -> None:
    checkpoint_path = tmp_path / "explicit.pt"
    checkpoint_path.touch()
    checkpoint_dict = {
        "train_model": {"model.weight": "explicit"},
        "model_class_path": "package.TaskModel",
        "model_init_args": {"model_name": "edgecrafter/ecvitt-ltdetr"},
    }
    fabric = mocker.MagicMock()
    fabric.load.return_value = checkpoint_dict
    download_checkpoint = mocker.patch(
        "lightly_train._commands.train_task_helpers.task_model_helpers.download_checkpoint"
    )

    _, resolved_path, resolved_model, _ = load_checkpoint(
        fabric=fabric,
        out_dir=tmp_path / "out",
        resume_interrupted=False,
        model="ltdetrv2-s-coco",
        checkpoint=checkpoint_path,
        task="object_detection",
    )

    assert resolved_path == checkpoint_path.resolve()
    assert resolved_model == "edgecrafter/ecvitt-ltdetr"
    download_checkpoint.assert_not_called()


def test_load_checkpoint__explicit_checkpoint_rejects_incompatible_model_family(
    mocker: MockerFixture, tmp_path: Path
) -> None:
    checkpoint_path = tmp_path / "explicit.pt"
    checkpoint_path.touch()
    fabric = mocker.MagicMock()
    fabric.load.return_value = {
        "train_model": {"model.weight": "explicit"},
        "model_class_path": "package.TaskModel",
        "model_init_args": {"model_name": "edgecrafter/ecvitt-ltdetr"},
    }

    with pytest.raises(ValueError, match="incompatible task-model families"):
        load_checkpoint(
            fabric=fabric,
            out_dir=tmp_path / "out",
            resume_interrupted=False,
            model="picodet/s-416",
            checkpoint=checkpoint_path,
            task="object_detection",
        )


def test_load_checkpoint__explicit_legacy_checkpoint_uses_model_fallback(
    mocker: MockerFixture, tmp_path: Path
) -> None:
    checkpoint_path = tmp_path / "legacy.ckpt"
    checkpoint_path.touch()
    fabric = mocker.MagicMock()
    fabric.load.return_value = {
        "train_model": {"model.weight": "legacy"},
        "model_class_path": "",
    }

    checkpoint, _, resolved_model, model_init_args = load_checkpoint(
        fabric=fabric,
        out_dir=tmp_path / "out",
        resume_interrupted=False,
        model="ltdetrv2-s",
        checkpoint=checkpoint_path,
        task="object_detection",
    )

    assert resolved_model == "ltdetrv2-s"
    assert model_init_args == {}
    assert checkpoint is not None
    assert checkpoint["train_model_state_dict"] == {"model.weight": "legacy"}


def test_load_checkpoint__resume_ignores_downloadable_model(
    mocker: MockerFixture, tmp_path: Path
) -> None:
    out_dir = tmp_path / "out"
    checkpoint_path = out_dir / "checkpoints" / "last.ckpt"
    checkpoint_path.parent.mkdir(parents=True)
    torch.save(
        {"model_init_args": {"model_name": "edgecrafter/ecvitt-ltdetr"}},
        checkpoint_path,
    )
    fabric = mocker.MagicMock()
    download_checkpoint = mocker.patch(
        "lightly_train._commands.train_task_helpers.task_model_helpers.download_checkpoint"
    )

    result = load_checkpoint(
        fabric=fabric,
        out_dir=out_dir,
        resume_interrupted=True,
        model="ltdetrv2-s-coco",
        checkpoint=None,
        task="object_detection",
    )

    assert result == (
        None,
        checkpoint_path,
        "edgecrafter/ecvitt-ltdetr",
        {"model_name": "edgecrafter/ecvitt-ltdetr"},
    )
    download_checkpoint.assert_not_called()
    fabric.load.assert_not_called()


def test_get_train_model_args_and_transform_args__propagate_patch_size_to_scale_jitter() -> (
    None
):
    data_args = YOLOObjectDetectionDataArgs(
        path=Path("/tmp/data"),
        train=Path("train") / "images",
        val=Path("val") / "images",
        names={0: "class_0", 1: "class_1"},
    )

    train_model_args = cast(
        LTDETRObjectDetectionTrainArgs,
        get_train_model_args(
            model_args={"patch_size": 14},
            model_args_cls=LTDETRObjectDetectionTrainArgs,
            total_steps=1000,
            gradient_accumulation_steps=1,
            num_batches_per_epoch_per_device=100,
            model_name="dinov3/vitt16-notpretrained-ltdetr",
            model_init_args={},
            data_args=data_args,
        ),
    )

    resolved_model_init_args: dict[str, int] = {}
    if isinstance(train_model_args.patch_size, int):
        resolved_model_init_args["patch_size"] = train_model_args.patch_size

    train_transform_args, _ = get_transform_args(
        train_model_cls=LTDETRObjectDetectionTrain,
        model_name="dinov3/vitt16-notpretrained-ltdetr",
        transform_args=None,
        ignore_index=None,
        model_init_args=resolved_model_init_args,
        total_steps=1000,
        num_batches_per_epoch_per_device=100,
        gradient_accumulation_steps=1,
    )

    train_transform_args = cast(
        LTDETRObjectDetectionTrainTransformArgs, train_transform_args
    )

    assert train_model_args.patch_size == 14
    assert train_transform_args.scale_jitter is not None
    assert train_transform_args.scale_jitter.divisible_by == 28


@pytest.mark.parametrize("flip_idx", [None, [0, 2, 1]])
def test_get_transform_args__flip_idx(flip_idx: list[int] | None) -> None:
    train_transform_args, _ = get_transform_args(
        train_model_cls=LTDETRKeypointDetectionTrain,
        model_name="ltdetrv2-pose-s",
        transform_args=None,
        ignore_index=None,
        model_init_args={},
        total_steps=1000,
        num_batches_per_epoch_per_device=100,
        gradient_accumulation_steps=1,
        flip_idx=flip_idx,
    )

    assert isinstance(train_transform_args, LTDETRKeypointDetectionTrainTransformArgs)
    assert train_transform_args.flip_idx == flip_idx
    # Flips would swap left and right without a mapping.
    assert (train_transform_args.random_flip is None) == (flip_idx is None)


def test_get_train_model_args_and_transform_args__propagate_dinov2_patch_size_to_scale_jitter() -> (
    None
):
    data_args = YOLOObjectDetectionDataArgs(
        path=Path("/tmp/data"),
        train=Path("train") / "images",
        val=Path("val") / "images",
        names={0: "class_0", 1: "class_1"},
    )

    train_model_args = cast(
        DINOv2LTDETRObjectDetectionTrainArgsV2,
        get_train_model_args(
            model_args={},
            model_args_cls=DINOv2LTDETRObjectDetectionTrainArgsV2,
            total_steps=1000,
            gradient_accumulation_steps=1,
            num_batches_per_epoch_per_device=100,
            model_name="dinov2/vits14-ltdetr",
            model_init_args={},
            data_args=data_args,
        ),
    )

    resolved_model_init_args: dict[str, int] = {
        "patch_size": train_model_args.patch_size
    }

    train_transform_args, _ = get_transform_args(
        train_model_cls=LTDETRObjectDetectionTrain,
        model_name="dinov2/vits14-ltdetr",
        transform_args=None,
        ignore_index=None,
        model_init_args=resolved_model_init_args,
        total_steps=1000,
        num_batches_per_epoch_per_device=100,
        gradient_accumulation_steps=1,
    )

    # "dinov2/..." model names dispatch to DINOv2LTDETRObjectDetectionTrainTransformArgsV2,
    # not the generic LTDETRObjectDetectionTrainTransformArgs. This carries the original
    # patch-14-tuned scale-jitter sizes directly rather than deriving them from the
    # generic patch-16-tuned list via rounding, which previously silently dropped the
    # 560 and 784 sizes.
    train_transform_args = cast(
        DINOv2LTDETRObjectDetectionTrainTransformArgsV2, train_transform_args
    )

    assert train_model_args.patch_size == 14
    assert train_transform_args.scale_jitter is not None
    assert train_transform_args.scale_jitter.divisible_by is None
    assert train_transform_args.scale_jitter.sizes == [
        (476, 476),
        (504, 504),
        (532, 532),
        (560, 560),
        (588, 588),
        (616, 616),
        *([(644, 644)] * 20),
        (672, 672),
        (700, 700),
        (728, 728),
        (756, 756),
        (784, 784),
        (812, 812),
    ]


def test_get_transform_args__user_image_size() -> None:
    train_transform_args, _ = get_transform_args(
        train_model_cls=LTDETRObjectDetectionTrain,
        model_name="dinov3/vitt16-notpretrained-ltdetr",
        transform_args={"image_size": (1280, 1280)},
        ignore_index=None,
        model_init_args={"patch_size": 16},
        total_steps=1000,
        num_batches_per_epoch_per_device=100,
        gradient_accumulation_steps=1,
    )

    train_transform_args = cast(
        LTDETRObjectDetectionTrainTransformArgs, train_transform_args
    )
    assert train_transform_args.scale_jitter is not None
    assert train_transform_args.scale_jitter.sizes is not None
    assert train_transform_args.scale_jitter.sizes[0] == (960, 960)
    assert train_transform_args.scale_jitter.sizes[-1] == (1600, 1600)
    assert train_transform_args.mosaic is not None
    # Half of the largest scale jitter size.
    assert train_transform_args.mosaic.output_size == 800
    assert train_transform_args.scale_jitter_max_size == (1600, 1600)


def test_get_transform_args__scale_jitter_disabled_by_schedule() -> None:
    train_transform_args, val_transform_args = get_transform_args(
        train_model_cls=LTDETRObjectDetectionTrain,
        model_name="dinov3/vitt16-notpretrained-ltdetr",
        transform_args=None,
        ignore_index=None,
        model_init_args={"patch_size": 16},
        total_steps=1,
        num_batches_per_epoch_per_device=1,
        gradient_accumulation_steps=100,
    )

    train_transform_args = cast(
        LTDETRObjectDetectionTrainTransformArgs, train_transform_args
    )
    assert train_transform_args.scale_jitter is None
    assert train_transform_args.mosaic is None
    assert not train_transform_args.has_auto()
    assert not val_transform_args.has_auto()

    # Images must have the image size and not the largest scale jitter size.
    transform = LTDETRObjectDetectionTransform(train_transform_args)
    collate_fn = LTDETRObjectDetectionCollateFunction(
        split="train", transform_args=train_transform_args
    )
    sample = transform(
        {
            "image": np.zeros((900, 1600, 3), dtype=np.uint8),
            "bboxes": np.array([[0.5, 0.5, 0.5, 0.5]]),
            "class_labels": np.array([0]),
        }
    )
    batch = collate_fn(
        [
            {
                "image_path": "img.png",
                "image": sample["image"],  # type: ignore[typeddict-item]
                "bboxes": sample["bboxes"],  # type: ignore[typeddict-item]
                "classes": sample["class_labels"],  # type: ignore[typeddict-item]
                "original_size": (1600, 900),
            }
        ]
    )
    assert batch["image"].shape == (1, 3, 640, 640)


def test_get_train_model_cls__dinov2_ltdetr_routes_to_generic_pipeline() -> None:
    assert (
        get_train_model_cls(model_name="dinov2/vits14-ltdetr", task="object_detection")
        is LTDETRObjectDetectionTrain
    )
    assert (
        get_train_model_cls(
            model_name="dinov2/vits14-notpretrained-ltdetr",
            task="object_detection",
        )
        is LTDETRObjectDetectionTrain
    )


def test_get_train_transform_cls__dinov2_ltdetr_routes_to_dinov2_transform() -> None:
    assert (
        LTDETRObjectDetectionTrain.get_train_transform_cls("dinov2/vits14-ltdetr")
        is DINOv2LTDETRObjectDetectionTrainTransformV2
    )
    assert (
        LTDETRObjectDetectionTrain.get_val_transform_cls("dinov2/vits14-ltdetr")
        is DINOv2LTDETRObjectDetectionValTransformV2
    )


def test_get_train_transform_cls__dinov3_ltdetr_routes_to_generic_transform() -> None:
    assert (
        LTDETRObjectDetectionTrain.get_train_transform_cls(
            "dinov3/vitt16-notpretrained-ltdetr"
        )
        is LTDETRObjectDetectionTrainTransform
    )
    assert (
        LTDETRObjectDetectionTrain.get_val_transform_cls(
            "dinov3/vitt16-notpretrained-ltdetr"
        )
        is LTDETRObjectDetectionValTransform
    )


def test_get_train_model_cls__dinov2_ltdetr_dsp_is_unsupported() -> None:
    # The DSP variant has no equivalent config in the generic pipeline's
    # LTDETR_MODEL_REGISTRY. This must keep raising.
    with pytest.raises(ValueError, match="Unsupported model name"):
        get_train_model_cls(
            model_name="dinov2/vits14-ltdetr-dsp", task="object_detection"
        )


def _make_dataset(num_samples: int) -> TaskDataset:
    return cast(TaskDataset, TensorDataset(torch.zeros(num_samples)))


@pytest.mark.parametrize(
    "batch_size, gradient_accumulation_steps, num_devices, expected",
    [
        ("auto", "auto", 1, TrainBatchInfo(16, 16, 1, 16, 6)),
        ("auto", "auto", 2, TrainBatchInfo(8, 16, 1, 16, 6)),
        (4, "auto", 2, TrainBatchInfo(2, 4, 4, 16, 24)),
        (6, "auto", 2, TrainBatchInfo(3, 6, 2, 12, 16)),
        (32, "auto", 2, TrainBatchInfo(16, 32, 1, 32, 3)),
        (8, 2, 2, TrainBatchInfo(4, 8, 2, 16, 12)),
        (8, 1, 2, TrainBatchInfo(4, 8, 1, 8, 12)),
        ("auto", 1, 2, TrainBatchInfo(8, 16, 1, 16, 6)),
        ("auto", 4, 1, TrainBatchInfo(4, 4, 4, 16, 24)),
        ("auto", 4, 2, TrainBatchInfo(2, 4, 4, 16, 24)),
        # Rounded down to a multiple of the number of devices.
        ("auto", 3, 2, TrainBatchInfo(2, 4, 3, 12, 24)),
        ("auto", 1, 3, TrainBatchInfo(5, 15, 1, 15, 6)),
    ],
)
def test_get_train_batch_info(
    batch_size: int | Literal["auto"],
    gradient_accumulation_steps: int | Literal["auto"],
    num_devices: int,
    expected: TrainBatchInfo,
) -> None:
    info = get_train_batch_info(
        batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        reference_effective_global_batch_size=16,
        dataset=_make_dataset(num_samples=96),
        num_devices=num_devices,
        loader_args=None,
    )
    assert info == expected


@pytest.mark.parametrize("num_samples", [3, 31, 32, 100])
@pytest.mark.parametrize("num_devices", [1, 2, 4])
@pytest.mark.parametrize("drop_last", [None, True, False])
def test_get_train_batch_info__num_batches_matches_distributed_dataloader(
    num_samples: int, num_devices: int, drop_last: bool | None
) -> None:
    dataset = _make_dataset(num_samples=num_samples)
    loader_args: dict[str, Any] = {"batch_size": 8}
    if drop_last is not None:
        loader_args["drop_last"] = drop_last
    info = get_train_batch_info(
        batch_size="auto",
        gradient_accumulation_steps="auto",
        reference_effective_global_batch_size=16,
        dataset=dataset,
        num_devices=num_devices,
        loader_args=loader_args,
    )
    dataloader = get_train_dataloader(
        dataset=dataset,
        batch_size_per_device=info.batch_size_per_device,
        num_workers=0,
        loader_args={
            **loader_args,
            "sampler": DistributedSampler(dataset, num_replicas=num_devices, rank=0),
            "shuffle": False,
        },
    )
    assert info.batch_size_per_device == 8
    assert info.num_batches_per_epoch_per_device == len(dataloader)


@pytest.mark.parametrize("scale_jitter, expected", [({}, False), (None, True)])
def test_disable_persistent_workers_for_step_aware_transforms(
    scale_jitter: dict[str, Any] | None, expected: bool
) -> None:
    transform_args = PicoDetObjectDetectionTrainTransformArgs.model_validate(
        {"image_size": (64, 64), "scale_jitter": scale_jitter}
    )
    transform_args.resolve_auto(model_init_args={})
    loader_args = {"persistent_workers": True, "prefetch_factor": 3}

    dataloader = get_train_dataloader(
        dataset=_make_dataset(num_samples=4),
        batch_size_per_device=2,
        num_workers=2,
        loader_args=disable_persistent_workers_for_step_aware_transforms(
            loader_args,
            LTDETRObjectDetectionTransform(transform_args),
            LTDETRObjectDetectionCollateFunction(
                split="train", transform_args=transform_args
            ),
        ),
    )

    assert dataloader.persistent_workers is expected
    assert dataloader.prefetch_factor == 3
    assert loader_args["persistent_workers"] is True


@pytest.mark.parametrize(
    "sampler, num_devices, expected",
    [
        (RandomSampler(range(96), replacement=True, num_samples=40), 1, 5),
        # Fabric replaces the sampler and ignores its length.
        (RandomSampler(range(96), replacement=True, num_samples=40), 2, 12),
        (SequentialSampler(range(40)), 2, 12),
        (WeightedRandomSampler([1.0] * 96, num_samples=40), 1, 5),
        (WeightedRandomSampler([1.0] * 96, num_samples=40), 2, 5),
    ],
)
def test_get_train_batch_info__sampler(
    sampler: Sampler[int], num_devices: int, expected: int
) -> None:
    info = get_train_batch_info(
        batch_size=8,
        gradient_accumulation_steps=1,
        reference_effective_global_batch_size=16,
        dataset=_make_dataset(num_samples=96),
        num_devices=num_devices,
        loader_args={"sampler": sampler},
    )
    assert info.num_batches_per_epoch_per_device == expected


def test_get_train_batch_info__auto_batch_size_exceeds_reference(
    caplog: LogCaptureFixture,
) -> None:
    with caplog.at_level("WARNING"):
        info = get_train_batch_info(
            batch_size="auto",
            gradient_accumulation_steps=32,
            reference_effective_global_batch_size=16,
            dataset=_make_dataset(num_samples=96),
            num_devices=2,
            loader_args=None,
        )
    assert info == TrainBatchInfo(1, 2, 32, 64, 48)
    assert "effective global batch size of 64" in caplog.text


def test_get_train_batch_info__loader_args_batch_size_takes_precedence(
    caplog: LogCaptureFixture,
) -> None:
    with caplog.at_level("WARNING"):
        info = get_train_batch_info(
            batch_size="auto",
            gradient_accumulation_steps=32,
            reference_effective_global_batch_size=16,
            dataset=_make_dataset(num_samples=96),
            num_devices=2,
            loader_args={"batch_size": 4},
        )
    assert info == TrainBatchInfo(4, 8, 32, 256, 12)
    assert "effective global batch size" not in caplog.text


@pytest.mark.parametrize("batch_size", [8, "auto"])
def test_get_train_batch_info__invalid_gradient_accumulation_steps(
    batch_size: int | Literal["auto"],
) -> None:
    with pytest.raises(ValueError, match="gradient_accumulation_steps must be >= 1"):
        get_train_batch_info(
            batch_size=batch_size,
            gradient_accumulation_steps=0,
            reference_effective_global_batch_size=16,
            dataset=_make_dataset(num_samples=96),
            num_devices=1,
            loader_args=None,
        )


def _save_and_resume(tmp_path: Path, checkpoint: dict[str, Any]) -> TrainTaskState:
    fabric = Fabric(accelerator="cpu", devices=1)
    checkpoint_path = tmp_path / "last.ckpt"
    fabric.save(path=checkpoint_path, state=checkpoint)
    state = cast(TrainTaskState, {"step": -1})
    resume_from_checkpoint(fabric=fabric, state=state, checkpoint_path=checkpoint_path)
    return state


def test_resume_from_checkpoint__same_version(
    tmp_path: Path, caplog: LogCaptureFixture
) -> None:
    with caplog.at_level("WARNING"):
        state = _save_and_resume(
            tmp_path=tmp_path,
            checkpoint={"step": 5, "lightly_train_version": lightly_train.__version__},
        )
    assert state["step"] == 5
    assert "installed version" not in caplog.text


@pytest.mark.parametrize(
    "checkpoint, expected",
    [
        ({"step": 5, "lightly_train_version": "0.0.1"}, "LightlyTrain 0.0.1"),
        ({"step": 5}, "an older LightlyTrain version"),
    ],
)
def test_resume_from_checkpoint__different_version(
    checkpoint: dict[str, Any], expected: str, tmp_path: Path, caplog: LogCaptureFixture
) -> None:
    with caplog.at_level("WARNING"):
        state = _save_and_resume(tmp_path=tmp_path, checkpoint=checkpoint)
    assert state["step"] == 5
    assert f"saved with {expected}" in caplog.text


def test_convert_sync_batchnorm__multi_gpu(mocker: MockerFixture) -> None:
    fabric = mocker.Mock(spec=Fabric, device=torch.device("cuda", 0), world_size=2)
    frozen = Sequential(Conv2d(4, 4, 1), BatchNorm2d(4)).eval()
    model = Sequential(Conv2d(3, 4, 1), BatchNorm2d(4), frozen, BatchNorm1d(4))
    params = dict(model.named_parameters())
    state_dict_keys = list(model.state_dict())

    converted = convert_sync_batchnorm(model=model, fabric=fabric)

    assert isinstance(converted[1], SyncBatchNorm)
    assert isinstance(converted[2], Sequential)
    assert isinstance(converted[2][1], SyncBatchNorm)
    assert isinstance(converted[3], SyncBatchNorm)
    assert converted[1].training
    assert not converted[2][1].training
    assert list(converted.state_dict()) == state_dict_keys
    converted_params = dict(converted.named_parameters())
    assert converted_params.keys() == params.keys()
    assert all(converted_params[name] is param for name, param in params.items())


@pytest.mark.parametrize(
    ("device", "world_size"), [("cuda", 1), ("cpu", 1), ("cpu", 2), ("mps", 1)]
)
def test_convert_sync_batchnorm__not_converted(
    mocker: MockerFixture, device: str, world_size: int
) -> None:
    fabric = mocker.Mock(
        spec=Fabric, device=torch.device(device), world_size=world_size
    )
    model = Sequential(Conv2d(3, 4, 1), BatchNorm2d(4))

    converted = convert_sync_batchnorm(model=model, fabric=fabric)

    assert converted is model
    assert type(converted[1]) is BatchNorm2d


def test_get_best_metrics__no_previous_best() -> None:
    last = AggregatedMetricValues(
        metric_values={"val_metric/acc": 0.8},
        watch_metric="val_metric/acc",
        watch_metric_value=0.8,
        watch_metric_mode="max",
        best_head_name=None,
        best_head_metric_values=None,
    )
    result = get_best_metrics(
        best_agg_metric_values=None,
        last_agg_metric_values=last,
        step=0,
        metric_args=TaskMetricArgs(watch_metric="val_metric/acc"),
    )
    assert result.agg_metric_values is last
    assert result.step == 0


def test_get_best_metrics__max_mode_improvement() -> None:
    prev = AggregatedMetricValues(
        metric_values={"val_metric/acc": 0.5},
        watch_metric="val_metric/acc",
        watch_metric_value=0.5,
        watch_metric_mode="max",
        best_head_name=None,
        best_head_metric_values=None,
    )
    best = BestAggregatedMetricValues(agg_metric_values=prev, step=0)
    last = AggregatedMetricValues(
        metric_values={"val_metric/acc": 0.8},
        watch_metric="val_metric/acc",
        watch_metric_value=0.8,
        watch_metric_mode="max",
        best_head_name=None,
        best_head_metric_values=None,
    )
    result = get_best_metrics(
        best_agg_metric_values=best,
        last_agg_metric_values=last,
        step=1,
        metric_args=TaskMetricArgs(watch_metric="val_metric/acc"),
    )
    assert result.agg_metric_values is last
    assert result.step == 1


def test_get_best_metrics__max_mode_no_improvement() -> None:
    prev = AggregatedMetricValues(
        metric_values={"val_metric/acc": 0.9},
        watch_metric="val_metric/acc",
        watch_metric_value=0.9,
        watch_metric_mode="max",
        best_head_name=None,
        best_head_metric_values=None,
    )
    best = BestAggregatedMetricValues(agg_metric_values=prev, step=0)
    last = AggregatedMetricValues(
        metric_values={"val_metric/acc": 0.7},
        watch_metric="val_metric/acc",
        watch_metric_value=0.7,
        watch_metric_mode="max",
        best_head_name=None,
        best_head_metric_values=None,
    )
    result = get_best_metrics(
        best_agg_metric_values=best,
        last_agg_metric_values=last,
        step=1,
        metric_args=TaskMetricArgs(watch_metric="val_metric/acc"),
    )
    assert result is best


def test_get_best_metrics__min_mode_improvement() -> None:
    prev = AggregatedMetricValues(
        metric_values={"val_loss": 0.8},
        watch_metric="val_loss",
        watch_metric_value=0.8,
        watch_metric_mode="min",
        best_head_name=None,
        best_head_metric_values=None,
    )
    best = BestAggregatedMetricValues(agg_metric_values=prev, step=0)
    last = AggregatedMetricValues(
        metric_values={"val_loss": 0.3},
        watch_metric="val_loss",
        watch_metric_value=0.3,
        watch_metric_mode="min",
        best_head_name=None,
        best_head_metric_values=None,
    )
    result = get_best_metrics(
        best_agg_metric_values=best,
        last_agg_metric_values=last,
        step=2,
        metric_args=TaskMetricArgs(watch_metric="val_loss"),
    )
    assert result.agg_metric_values is last
    assert result.step == 2


def test_get_best_metrics__min_mode_no_improvement() -> None:
    prev = AggregatedMetricValues(
        metric_values={"val_loss": 0.3},
        watch_metric="val_loss",
        watch_metric_value=0.3,
        watch_metric_mode="min",
        best_head_name=None,
        best_head_metric_values=None,
    )
    best = BestAggregatedMetricValues(agg_metric_values=prev, step=0)
    last = AggregatedMetricValues(
        metric_values={"val_loss": 0.9},
        watch_metric="val_loss",
        watch_metric_value=0.9,
        watch_metric_mode="min",
        best_head_name=None,
        best_head_metric_values=None,
    )
    result = get_best_metrics(
        best_agg_metric_values=best,
        last_agg_metric_values=last,
        step=2,
        metric_args=TaskMetricArgs(watch_metric="val_loss"),
    )
    assert result is best


def test_get_best_metrics__missing_watch_metric(caplog: LogCaptureFixture) -> None:
    # watch_metric configured but not present in computed metrics
    # last is returned as best since no valid best exists.
    prev = AggregatedMetricValues(
        metric_values={"val_metric/acc": 0.9},
        watch_metric=None,
        watch_metric_value=None,
        watch_metric_mode=None,
        best_head_name=None,
        best_head_metric_values=None,
    )
    best = BestAggregatedMetricValues(agg_metric_values=prev, step=0)
    last = AggregatedMetricValues(
        metric_values={"val_metric/acc": 0.95},
        watch_metric=None,
        watch_metric_value=None,
        watch_metric_mode=None,
        best_head_name=None,
        best_head_metric_values=None,
    )
    with caplog.at_level("WARNING"):
        result = get_best_metrics(
            best_agg_metric_values=best,
            last_agg_metric_values=last,
            step=1,
            metric_args=TaskMetricArgs(watch_metric="val_metric/nonexistent"),
        )
    assert "Unknown watch metric" in caplog.text
    assert result.agg_metric_values is last
    assert result.step == 1


def test_get_best_metrics__different_watch_metric_raises() -> None:
    prev = AggregatedMetricValues(
        metric_values={"val_metric/acc": 0.9},
        watch_metric="val_metric/acc",
        watch_metric_value=0.9,
        watch_metric_mode="max",
        best_head_name=None,
        best_head_metric_values=None,
    )
    best = BestAggregatedMetricValues(agg_metric_values=prev, step=0)
    last = AggregatedMetricValues(
        metric_values={"val_loss": 0.1},
        watch_metric="val_loss",
        watch_metric_value=0.1,
        watch_metric_mode="min",
        best_head_name=None,
        best_head_metric_values=None,
    )

    with pytest.raises(
        RuntimeError,
        match="Best and last aggregated metrics use different watch metrics",
    ):
        get_best_metrics(
            best_agg_metric_values=best,
            last_agg_metric_values=last,
            step=1,
            metric_args=TaskMetricArgs(watch_metric="val_metric/acc"),
        )


def _make_timer_agg() -> TimerAggregateMetrics:
    return TimerAggregateMetrics(
        step_total_times={"train_step": 1.0, "train_dataload": 0.2},
        step_counts={"train_step": 1, "train_dataload": 1},
        phase_gpu_utils={},
        phase_gpu_max_mem={},
    )


def test_log_step__includes_gradient_norm(caplog: LogCaptureFixture) -> None:
    with caplog.at_level("INFO"):
        log_step(
            split="train",
            step=0,
            max_steps=10,
            epoch=0,
            agg_metric_values=None,
            task="image_classification",
            timer_agg=_make_timer_agg(),
            num_samples_per_step_global=4,
            learning_rate=1e-3,
            gradient_norm=12.3456,
        )
    assert "grad_norm: 12.3456" in caplog.text


def test_log_step__omits_gradient_norm_when_none(caplog: LogCaptureFixture) -> None:
    with caplog.at_level("INFO"):
        log_step(
            split="train",
            step=0,
            max_steps=10,
            epoch=0,
            agg_metric_values=None,
            task="image_classification",
            timer_agg=_make_timer_agg(),
            num_samples_per_step_global=4,
            learning_rate=1e-3,
            gradient_norm=None,
        )
    assert "grad_norm" not in caplog.text


def _make_accumulation_timer_agg() -> TimerAggregateMetrics:
    # 2 train steps with 4 gradient accumulation steps and 5 val steps.
    return TimerAggregateMetrics(
        step_total_times={
            "train_step": 4.0,
            "train_dataload": 1.0,
            "val_step": 5.0,
            "val_dataload": 0.5,
        },
        step_counts={
            "train_step": 2,
            "train_dataload": 8,
            "val_step": 5,
            "val_dataload": 5,
        },
        phase_gpu_utils={},
        phase_gpu_max_mem={},
    )


@pytest.mark.parametrize("split, expected", [("train", "0.50s"), ("val", "0.10s")])
def test_log_step__data_time(
    split: Literal["train", "val"], expected: str, caplog: LogCaptureFixture
) -> None:
    with caplog.at_level("INFO"):
        log_step(
            split=split,
            step=0,
            max_steps=10,
            epoch=0,
            agg_metric_values=None,
            task="image_classification",
            timer_agg=_make_accumulation_timer_agg(),
            num_samples_per_step_global=4,
        )
    assert f"Data Time {expected}" in caplog.text


@pytest.mark.parametrize("split, expected", [("train", 0.5), ("val", 0.1)])
def test_add_timer_logs__data_time(
    split: Literal["train", "val"], expected: float
) -> None:
    log_dict: dict[str, float] = {}
    add_timer_logs(
        timer_agg=_make_accumulation_timer_agg(),
        log_dict=log_dict,
        split=split,
        num_samples_per_step_global=4,
    )
    assert log_dict[f"profiling/{split}_data_time_sec"] == pytest.approx(expected)
