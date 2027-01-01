#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

import contextlib
import logging
from typing import Any, Literal, Union

import torch
from lightning_fabric import Fabric
from lightning_fabric.accelerators.accelerator import Accelerator
from lightning_fabric.connector import _PRECISION_INPUT  # type: ignore[attr-defined]
from lightning_fabric.strategies.strategy import Strategy
from pydantic import ConfigDict, Field, field_validator
from torch.optim import Optimizer  # type: ignore[attr-defined]
from typing_extensions import Annotated, override

import lightly_train
from lightly_train import (
    _float32_matmul_precision,
    _logging,
    _system,
    _torch_compile,
    _torch_helpers,
)
from lightly_train._commands import _warnings, common_helpers, data_helpers
from lightly_train._commands import train_task_helpers as helpers
from lightly_train._commands.train_task_helpers import BestAggregatedMetricValues
from lightly_train._configs import validate
from lightly_train._configs.config import PydanticConfig
from lightly_train._configs.validate import no_auto
from lightly_train._data import data_helpers as data_arg_helpers
from lightly_train._data.coco_object_detection_dataset import (
    COCOObjectDetectionDataArgs,
)
from lightly_train._data.image_classification_dataset import (
    ImageClassificationMulticlassDataArgs,
    ImageClassificationMultilabelDataArgs,
)
from lightly_train._data.infinite_cycle_iterator import InfiniteCycleIterator
from lightly_train._data.instance_segmentation_dataset import (
    COCOInstanceSegmentationDataArgs,
    YOLOInstanceSegmentationDataArgs,
)
from lightly_train._data.keypoint_detection_dataset import (
    COCOKeypointDetectionDataArgs,
    YOLOKeypointDetectionDataArgs,
)
from lightly_train._data.mask_panoptic_segmentation_dataset import (
    MaskPanopticSegmentationDataArgs,
)
from lightly_train._data.mask_semantic_segmentation_dataset import (
    MaskSemanticSegmentationDataArgs,
)
from lightly_train._data.task_data_args import TaskDataArgs
from lightly_train._data.task_dataset import TaskDataset
from lightly_train._data.yolo_object_detection_dataset import (
    YOLOObjectDetectionDataArgs,
)
from lightly_train._data.yolo_oriented_object_detection_dataset import (
    YOLOOrientedObjectDetectionDataArgs,
)
from lightly_train._debug import debug_args, underflow_overflow
from lightly_train._debug.debug_args import DebugArgs
from lightly_train._debug.nan_capture import NaNCaptureMonitor
from lightly_train._debug.underflow_overflow import UnderflowOverflowMonitor
from lightly_train._events import tracker
from lightly_train._license import LICENSE_INFO
from lightly_train._loggers.task_logger_args import TaskLoggerArgs
from lightly_train._metrics.task_metric import (
    TORCHMETRICS_GEQ_1_5,
    AggregatedMetricValues,
    TaskMetricArgs,
)
from lightly_train._task_checkpoint import TaskSaveCheckpointArgs
from lightly_train._task_models.train_model import TrainModel, TrainModelArgs
from lightly_train._torch_compile import TorchCompileArgs
from lightly_train._train_task_state import (
    TrainTaskState,
)
from lightly_train._training_step_timer import CUDAUtilization, TrainingStepTimer
from lightly_train.errors import LightlyTrainError
from lightly_train.types import PathLike

logger = logging.getLogger(__name__)


def train_image_classification(
    *,
    out: PathLike,
    data: dict[str, Any] | PathLike,
    model: str,
    classification_task: Literal["multiclass", "multilabel"] = "multiclass",
    steps: int | Literal["auto"] = "auto",
    batch_size: int | Literal["auto"] = "auto",
    num_workers: int | Literal["auto"] = "auto",
    devices: int | str | list[int] = "auto",
    num_nodes: int = 1,
    resume_interrupted: bool = False,
    checkpoint: PathLike | None = None,
    reuse_class_head: bool = False,
    overwrite: bool = False,
    accelerator: str = "auto",
    strategy: str = "auto",
    precision: _PRECISION_INPUT | Literal["auto"] = "auto",
    float32_matmul_precision: Literal["auto", "highest", "high", "medium"] = "auto",
    seed: int = 0,
    logger_args: dict[str, Any] | None = None,
    model_args: dict[str, Any] | None = None,
    transform_args: dict[str, Any] | None = None,
    metric_args: dict[str, Any] | None = None,
    loader_args: dict[str, Any] | None = None,
    save_checkpoint_args: dict[str, Any] | None = None,
    torch_compile_args: dict[str, Any] | None = None,
    gradient_accumulation_steps: int | Literal["auto"] = "auto",
    debug_args: dict[str, Any] | None = None,
) -> None:
    """Train an image classification model.

    See the documentation for more information: https://docs.lightly.ai/train/stable/image_classification.html

        The training process can be monitored with TensorBoard:

    .. code-block:: bash

        tensorboard --logdir out

    After training, the last model checkpoint is saved in the out directory to:
    ``out/checkpoints/last.ckpt`` and also exported to ``out/exported_models/exported_last.pt``.

    Args:
        out:
            The output directory where the model checkpoints and logs are saved.
        data:
            The dataset configuration or path to a YAML file with the configuration.
            See the documentation for more information:
            https://docs.lightly.ai/train/stable/image_classification.html#data
        model:
            The model to train. For example, "dinov3/vitt16", or a path to a local model
            checkpoint.

            If you want to resume training from an interrupted or crashed run, use the
            ``resume_interrupted`` parameter.
        classification_task:
            The type of image classification task. Can be either "multiclass" or
            "multilabel". In a multiclass classification task, each image is assigned
            to exactly one class. In a multilabel classification task, each image can
            be assigned to multiple classes.
        steps:
            The number of training steps.
        batch_size:
            Global batch size. The batch size per device/GPU is inferred from this value
            and the number of devices and nodes. 'auto' uses the model's default batch
            size divided by ``gradient_accumulation_steps``.
        num_workers:
            Number of workers for the dataloader per device/GPU. 'auto' automatically
            sets the number of workers based on the available CPU cores.
        devices:
            Number of devices/GPUs for training. 'auto' automatically selects all
            available devices. The device type is determined by the ``accelerator``
            parameter.
        num_nodes:
            Number of nodes for distributed training.
        checkpoint:
            Use this parameter to further fine-tune a model from a previous fine-tuned
            checkpoint. The checkpoint must be a path to a checkpoint file, for example
            "checkpoints/model.ckpt". This will only load the model weights from the
            previous run. All other training state (e.g. optimizer state, epochs) from
            the previous run are not loaded.

            This option is equivalent to setting ``model="<path_to_checkpoint>"``.

            If you want to resume training from an interrupted or crashed run, use the
            ``resume_interrupted`` parameter instead.
        resume_interrupted:
            Set this to True if you want to resume training from an **interrupted or
            crashed** training run. This will pick up exactly where the training left
            off, including the optimizer state and the current step.

            - You must use the same ``out`` directory as the interrupted run.
            - You must **NOT** change any training parameters (e.g., learning rate, batch size, data, etc.).
            - This is intended for continuing the same run without modification.
        overwrite:
            Overwrite the output directory if it already exists. Warning, this might
            overwrite existing files in the directory!
        accelerator:
            Hardware accelerator. Can be one of ['cpu', 'gpu', 'mps', 'auto'].
            'auto' will automatically select the best accelerator available.
        strategy:
            Training strategy. For example 'ddp' or 'auto'. 'auto' automatically
            selects the best strategy available.
        precision:
            Training precision. By default 'auto', which uses 'bf16-mixed' if all
            selected GPUs support bfloat16 in hardware and '32-true' otherwise. Select
            '16-mixed' for mixed 16-bit precision, '32-true' for full 32-bit precision,
            or 'bf16-mixed' for mixed bfloat16 precision.
        float32_matmul_precision:
            Precision for float32 matrix multiplication. Can be one of ['auto',
            'highest', 'high', 'medium']. See https://docs.pytorch.org/docs/stable/generated/torch.set_float32_matmul_precision.html#torch.set_float32_matmul_precision
            for more information.
        seed:
            Random seed for reproducibility.
        logger_args:
            Logger arguments. Either None or a dictionary of logger names to either
            None or a dictionary of logger arguments. None uses the default loggers.
            To disable a logger, set it to None: ``logger_args={"tensorboard": None}``.
            To configure a logger, pass the respective arguments:
            ``logger_args={"mlflow": {"experiment_name": "my_experiment", ...}}``.
            See https://docs.lightly.ai/train/stable/image_classification.html#logging
            for more information.
        model_args:
            Model training arguments. Either None or a dictionary of model arguments.
        transform_args:
            Transform arguments. Either None or a dictionary of transform arguments.
            The image size and normalization parameters can be set with
            ``transform_args={"image_size": (height, width), "normalize": {"mean": (r, g, b), "std": (r, g, b)}}``
        metric_args:
            Metric arguments. Either None or a dictionary of metric arguments.
            Set ``metric_args={"train": True}`` to also log metrics on training data.
            Set ``metric_args={"classwise": True}`` to log per-class metrics.
            Set ``metric_args={"watch_metric": "val_metric/top1_acc_micro"}`` to configure the
            metric used to select the best checkpoint.
        loader_args:
            Arguments for the PyTorch DataLoader. Should only be used in special cases
            as default values are automatically set. Prefer to use the `batch_size` and
            `num_workers` arguments instead. For details, see:
            https://pytorch.org/docs/stable/data.html#torch.utils.data.DataLoader
        save_checkpoint_args:
            Arguments to configure the saving of checkpoints. The checkpoint frequency
            can be set with ``save_checkpoint_args={"save_every_num_steps": 100}``.
        torch_compile_args:
            Arguments to configure model compilation with torch.compile. The arguments
            are directly passed to torch.compile. Model compilation is disabled for most
            models by default. Set ``torch_compile_args={"disable": True}`` to disable
            it if you encounter any issues.
        gradient_accumulation_steps:
            Number of gradient accumulation steps. 'auto' automatically enables
            gradient accumulation when batch_size is smaller than the model's default
            batch size, using ``max(1, default_batch_size // batch_size)`` steps to
            keep the effective batch size and learning rate close to the model defaults.
            Set to 1 to explicitly disable gradient accumulation. To reduce memory
            usage, either increase this value or decrease ``batch_size`` and leave the
            other one on 'auto'.
        debug_args:
            Debug configuration dict. `None` disables debugging; keys
            configure individual debug tools. Supported keys are
            ``underflow_overflow`` (detect inf/nan activations and weights via
            forward hooks on all model modules) and ``nancapture`` (capture a
            replayable bad-batch snapshot when parameter gradients become
            non-finite). Reports/captures are written under ``out/debug/``.
            ``underflow_overflow`` cannot be combined with
            ``torch_compile_args={"disable": False}``.
    """
    kwargs = {**locals()}
    classification_task = kwargs.pop("classification_task")
    tracker.track_training_started(
        task_type="image_classification",
        model=model,
        method=classification_task,
        batch_size=batch_size,
        devices=devices,
        steps=steps,
    )
    task_to_config_cls: dict[str, type[TrainTaskConfig]] = {
        "multiclass": ImageClassificationMulticlassTrainTaskConfig,
        "multilabel": ImageClassificationMultilabelTrainTaskConfig,
    }
    try:
        config_cls = task_to_config_cls[classification_task]
    except KeyError:
        raise ValueError(
            f"Invalid classification_task: '{classification_task}'. Must be "
            f"one of {list(task_to_config_cls.keys())}."
        )
    return _train_task(config_cls=config_cls, **kwargs)


def train_image_classification_multihead(
    *,
    out: PathLike,
    data: dict[str, Any] | PathLike,
    model: str,
    classification_task: Literal["multiclass", "multilabel"] = "multiclass",
    steps: int | Literal["auto"] = "auto",
    batch_size: int | Literal["auto"] = "auto",
    num_workers: int | Literal["auto"] = "auto",
    devices: int | str | list[int] = "auto",
    num_nodes: int = 1,
    resume_interrupted: bool = False,
    checkpoint: PathLike | None = None,
    reuse_class_head: bool = False,
    overwrite: bool = False,
    accelerator: str = "auto",
    strategy: str = "auto",
    precision: _PRECISION_INPUT | Literal["auto"] = "auto",
    float32_matmul_precision: Literal["auto", "highest", "high", "medium"] = "auto",
    seed: int = 0,
    logger_args: dict[str, Any] | None = None,
    model_args: dict[str, Any] | None = None,
    transform_args: dict[str, Any] | None = None,
    metric_args: dict[str, Any] | None = None,
    loader_args: dict[str, Any] | None = None,
    save_checkpoint_args: dict[str, Any] | None = None,
    torch_compile_args: dict[str, Any] | None = None,
    gradient_accumulation_steps: int | Literal["auto"] = "auto",
    debug_args: dict[str, Any] | None = None,
) -> None:
    """Train an image classification model with multiple classification heads.

    This function trains multiple classification heads simultaneously with different
    learning rates, allowing you to experiment with different hyperparameters in a
    single training run. Each head is trained independently on the same features.

    The training process can be monitored with TensorBoard:

    .. code-block:: bash

        tensorboard --logdir out

    After training, the last model checkpoint is saved in the out directory to:
    ``out/checkpoints/last.ckpt`` and also exported to ``out/exported_models/exported_last.pt``.

    Args:
        out:
            The output directory where the model checkpoints and logs are saved.
        data:
            The dataset configuration or path to a YAML file with the configuration.
        model:
            The model to train. For example, "dinov3/vitt16", or a path to a local model
            checkpoint.
        classification_task:
            The type of image classification task. Can be either "multiclass" or
            "multilabel".
        steps:
            The number of training steps.
        batch_size:
            Global batch size. The batch size per device/GPU is inferred from this value
            and the number of devices and nodes. 'auto' uses the model's default batch
            size divided by ``gradient_accumulation_steps``.
        num_workers:
            Number of workers for the dataloader per device/GPU. 'auto' automatically
            sets the number of workers based on the available CPU cores.
        devices:
            Number of devices/GPUs for training. 'auto' automatically selects all
            available devices. The device type is determined by the ``accelerator``
            parameter.
        num_nodes:
            Number of nodes for distributed training.
        checkpoint:
            Use this parameter to further fine-tune a model from a previous fine-tuned
            checkpoint.
        resume_interrupted:
            Set this to True if you want to resume training from an interrupted or
            crashed training run.
        reuse_class_head:
            Set this to True if you want to keep the class head from the provided
            checkpoint.
        overwrite:
            Overwrite the output directory if it already exists.
        accelerator:
            Hardware accelerator. Can be one of ['cpu', 'gpu', 'mps', 'auto'].
        strategy:
            Training strategy. For example 'ddp' or 'auto'.
        precision:
            Training precision. By default 'auto', which uses 'bf16-mixed' if all
            selected GPUs support bfloat16 in hardware and '32-true' otherwise. Select
            '16-mixed' for mixed 16-bit precision, '32-true' for full 32-bit precision,
            or 'bf16-mixed' for mixed bfloat16 precision.
        float32_matmul_precision:
            Precision for float32 matrix multiplication.
        seed:
            Random seed for reproducibility.
        logger_args:
            Logger arguments.
        model_args:
            Model training arguments. Use ``model_args={"lr": [0.001, 0.01, 0.1]}``
            to train with multiple learning rates.
        transform_args:
            Transform arguments.
        metric_args:
            Metric arguments. Either None or a dictionary of metric arguments.
            Set ``metric_args={"train": True}`` to also log metrics on training data.
            Set ``metric_args={"classwise": True}`` to log per-class metrics.
            Set ``metric_args={"watch_metric": "val_metric/top1_acc_micro"}`` to configure the
            metric used to select the best checkpoint.
        loader_args:
            Arguments for the PyTorch DataLoader.
        save_checkpoint_args:
            Arguments to configure the saving of checkpoints. The checkpoint frequency
            can be set with ``save_checkpoint_args={"save_every_num_steps": 100}``.
        torch_compile_args:
            Arguments to configure model compilation with torch.compile. The arguments
            are directly passed to torch.compile. Model compilation is disabled for most
            models by default. Set ``torch_compile_args={"disable": True}`` to disable
            it if you encounter any issues.
        gradient_accumulation_steps:
            Number of gradient accumulation steps. 'auto' automatically enables
            gradient accumulation when batch_size is smaller than the model's default
            batch size, using ``max(1, default_batch_size // batch_size)`` steps to
            keep the effective batch size and learning rate close to the model defaults.
            Set to 1 to explicitly disable gradient accumulation. To reduce memory
            usage, either increase this value or decrease ``batch_size`` and leave the
            other one on 'auto'.
        debug_args:
            Debug configuration dict. `None` disables debugging; keys
            configure individual debug tools. Supported keys are
            ``underflow_overflow`` (detect inf/nan activations and weights via
            forward hooks on all model modules) and ``nancapture`` (capture a
            replayable bad-batch snapshot when parameter gradients become
            non-finite). Reports/captures are written under ``out/debug/``.
            ``underflow_overflow`` cannot be combined with
            ``torch_compile_args={"disable": False}``.
    """
    kwargs = {**locals()}
    classification_task = kwargs.pop("classification_task")
    tracker.track_training_started(
        task_type="image_classification_multihead",
        model=model,
        method=classification_task,
        batch_size=batch_size,
        devices=devices,
        steps=steps,
    )
    task_to_config_cls: dict[str, type[TrainTaskConfig]] = {
        "multiclass": ImageClassificationMultiheadMulticlassTrainTaskConfig,
        "multilabel": ImageClassificationMultiheadMultilabelTrainTaskConfig,
    }
    try:
        config_cls = task_to_config_cls[classification_task]
    except KeyError:
        raise ValueError(
            f"Invalid classification_task: '{classification_task}'. Must be "
            f"one of {list(task_to_config_cls.keys())}."
        )
    return _train_task(config_cls=config_cls, **kwargs)


def train_instance_segmentation(
    *,
    out: PathLike,
    data: dict[str, Any] | PathLike,
    model: str,
    steps: int | Literal["auto"] = "auto",
    batch_size: int | Literal["auto"] = "auto",
    num_workers: int | Literal["auto"] = "auto",
    devices: int | str | list[int] = "auto",
    num_nodes: int = 1,
    resume_interrupted: bool = False,
    checkpoint: PathLike | None = None,
    reuse_class_head: bool = False,
    overwrite: bool = False,
    accelerator: str = "auto",
    strategy: str = "auto",
    precision: _PRECISION_INPUT | Literal["auto"] = "auto",
    float32_matmul_precision: Literal["auto", "highest", "high", "medium"] = "auto",
    seed: int = 0,
    logger_args: dict[str, Any] | None = None,
    model_args: dict[str, Any] | None = None,
    transform_args: dict[str, Any] | None = None,
    metric_args: dict[str, Any] | None = None,
    loader_args: dict[str, Any] | None = None,
    save_checkpoint_args: dict[str, Any] | None = None,
    torch_compile_args: dict[str, Any] | None = None,
    gradient_accumulation_steps: int | Literal["auto"] = "auto",
    debug_args: dict[str, Any] | None = None,
) -> None:
    """Train an instance segmentation model.

    See the documentation for more information: https://docs.lightly.ai/train/stable/instance_segmentation/index.html

        The training process can be monitored with TensorBoard:

    .. code-block:: bash

        tensorboard --logdir out

    After training, the last model checkpoint is saved in the out directory to:
    ``out/checkpoints/last.ckpt`` and also exported to ``out/exported_models/exported_last.pt``.

    Args:
        out:
            The output directory where the model checkpoints and logs are saved.
        data:
            The dataset configuration or path to a YAML file with the configuration.
            See the documentation for more information:
            https://docs.lightly.ai/train/stable/instance_segmentation/eomt.html#instance-segmentation-eomt-data
        model:
            The model to train. For example, "dinov2/vits14-eomt",
            "dinov3/vits16-eomt-coco", or a path to a local model checkpoint.

            If you want to resume training from an interrupted or crashed run, use the
            ``resume_interrupted`` parameter.
        steps:
            The number of training steps.
        batch_size:
            Global batch size. The batch size per device/GPU is inferred from this value
            and the number of devices and nodes. 'auto' uses the model's default batch
            size divided by ``gradient_accumulation_steps``.
        num_workers:
            Number of workers for the dataloader per device/GPU. 'auto' automatically
            sets the number of workers based on the available CPU cores.
        devices:
            Number of devices/GPUs for training. 'auto' automatically selects all
            available devices. The device type is determined by the ``accelerator``
            parameter.
        num_nodes:
            Number of nodes for distributed training.
        checkpoint:
            Use this parameter to further fine-tune a model from a previous fine-tuned
            checkpoint. The checkpoint must be a path to a checkpoint file, for example
            "checkpoints/model.ckpt". This will only load the model weights from the
            previous run. All other training state (e.g. optimizer state, epochs) from
            the previous run are not loaded.

            This option is equivalent to setting ``model="<path_to_checkpoint>"``.

            If you want to resume training from an interrupted or crashed run, use the
            ``resume_interrupted`` parameter instead.
        reuse_class_head:
            Deprecated. Now the model will reuse the classification head by default only when the num_classes
            in the data config matches that in the checkpoint. Otherwise, the classification head will be re-initialized.
        resume_interrupted:
            Set this to True if you want to resume training from an **interrupted or
            crashed** training run. This will pick up exactly where the training left
            off, including the optimizer state and the current step.

            - You must use the same ``out`` directory as the interrupted run.
            - You must **NOT** change any training parameters (e.g., learning rate, batch size, data, etc.).
            - This is intended for continuing the same run without modification.
        overwrite:
            Overwrite the output directory if it already exists. Warning, this might
            overwrite existing files in the directory!
        accelerator:
            Hardware accelerator. Can be one of ['cpu', 'gpu', 'mps', 'auto'].
            'auto' will automatically select the best accelerator available.
        strategy:
            Training strategy. For example 'ddp' or 'auto'. 'auto' automatically
            selects the best strategy available.
        precision:
            Training precision. By default 'auto', which uses 'bf16-mixed' if all
            selected GPUs support bfloat16 in hardware and '32-true' otherwise. Select
            '16-mixed' for mixed 16-bit precision, '32-true' for full 32-bit precision,
            or 'bf16-mixed' for mixed bfloat16 precision.
        float32_matmul_precision:
            Precision for float32 matrix multiplication. Can be one of ['auto',
            'highest', 'high', 'medium']. See https://docs.pytorch.org/docs/stable/generated/torch.set_float32_matmul_precision.html#torch.set_float32_matmul_precision
            for more information.
        seed:
            Random seed for reproducibility.
        logger_args:
            Logger arguments. Either None or a dictionary of logger names to either
            None or a dictionary of logger arguments. None uses the default loggers.
            To disable a logger, set it to None: ``logger_args={"tensorboard": None}``.
            To configure a logger, pass the respective arguments:
            ``logger_args={"mlflow": {"experiment_name": "my_experiment", ...}}``.
            See https://docs.lightly.ai/train/stable/instance_segmentation/eomt.html#instance-segmentation-eomt-logging
            for more information.
        model_args:
            Model training arguments. Either None or a dictionary of model arguments.
        transform_args:
            Transform arguments. Either None or a dictionary of transform arguments.
            The image size and normalization parameters can be set with
            ``transform_args={"image_size": (height, width), "normalize": {"mean": (r, g, b), "std": (r, g, b)}}``
        metric_args:
            Metric arguments. Either None or a dictionary of metric arguments.
            Set ``metric_args={"train": True}`` to also log metrics on training data.
            Set ``metric_args={"classwise": True}`` to log per-class metrics.
            Set ``metric_args={"watch_metric": "val_metric/map"}`` to configure the
            metric used to select the best checkpoint.
        loader_args:
            Arguments for the PyTorch DataLoader. Should only be used in special cases
            as default values are automatically set. Prefer to use the `batch_size` and
            `num_workers` arguments instead. For details, see:
            https://pytorch.org/docs/stable/data.html#torch.utils.data.DataLoader
        save_checkpoint_args:
            Arguments to configure the saving of checkpoints. The checkpoint frequency
            can be set with ``save_checkpoint_args={"save_every_num_steps": 100}``.
        torch_compile_args:
            Arguments to configure model compilation with torch.compile. The arguments
            are directly passed to torch.compile. Model compilation is disabled for most
            models by default. Set ``torch_compile_args={"disable": True}`` to disable
            it if you encounter any issues.
        gradient_accumulation_steps:
            Number of gradient accumulation steps. 'auto' automatically enables
            gradient accumulation when batch_size is smaller than the model's default
            batch size, using ``max(1, default_batch_size // batch_size)`` steps to
            keep the effective batch size and learning rate close to the model defaults.
            Set to 1 to explicitly disable gradient accumulation. To reduce memory
            usage, either increase this value or decrease ``batch_size`` and leave the
            other one on 'auto'.
        debug_args:
            Debug configuration dict. `None` disables debugging; keys
            configure individual debug tools. Supported keys are
            ``underflow_overflow`` (detect inf/nan activations and weights via
            forward hooks on all model modules) and ``nancapture`` (capture a
            replayable bad-batch snapshot when parameter gradients become
            non-finite). Reports/captures are written under ``out/debug/``.
            ``underflow_overflow`` cannot be combined with
            ``torch_compile_args={"disable": False}``.
    """
    tracker.track_training_started(
        task_type="instance_segmentation",
        model=model,
        method="eomt",
        batch_size=batch_size,
        devices=devices,
        steps=steps,
    )
    return _train_task(config_cls=InstanceSegmentationTrainTaskConfig, **locals())


def train_keypoint_detection(
    *,
    out: PathLike,
    data: dict[str, Any] | PathLike,
    model: str,
    steps: int | Literal["auto"] = "auto",
    batch_size: int | Literal["auto"] = "auto",
    num_workers: int | Literal["auto"] = "auto",
    devices: int | str | list[int] = "auto",
    num_nodes: int = 1,
    resume_interrupted: bool = False,
    checkpoint: PathLike | None = None,
    overwrite: bool = False,
    accelerator: str = "auto",
    strategy: str = "auto",
    precision: _PRECISION_INPUT | Literal["auto"] = "auto",
    float32_matmul_precision: Literal["auto", "highest", "high", "medium"] = "auto",
    seed: int = 0,
    logger_args: dict[str, Any] | None = None,
    model_args: dict[str, Any] | None = None,
    transform_args: dict[str, Any] | None = None,
    metric_args: dict[str, Any] | None = None,
    loader_args: dict[str, Any] | None = None,
    save_checkpoint_args: dict[str, Any] | None = None,
    torch_compile_args: dict[str, Any] | None = None,
    gradient_accumulation_steps: int | Literal["auto"] = "auto",
    debug_args: dict[str, Any] | None = None,
) -> None:
    """Train a keypoint detection model.

    The training process can be monitored with TensorBoard:

    .. code-block:: bash

        tensorboard --logdir out

    After training, the last model checkpoint is saved in the out directory to:
    ``out/checkpoints/last.ckpt`` and also exported to ``out/exported_models/exported_last.pt``.

    Args:
        out:
            The output directory where the model checkpoints and logs are saved.
        data:
            The dataset configuration or path to a YAML file with the configuration.
            Supports the YOLO pose format (default) and the COCO keypoint format
            (``"format": "coco"``). For example:

            .. code-block:: python

                data = {
                    "path": "my_data_dir",
                    "train": "images/train",
                    "val": "images/val",
                    "names": {0: "person"},
                    "kpt_shape": (3, 3),
                    "flip_idx": [0, 2, 1],
                }

            Horizontal flips are disabled if ``flip_idx`` is not set.
        model:
            The model to train. For example, "ltdetrv2-pose-s", "ltdetrv2-pose-m",
            "ltdetrv2-pose-l", "ltdetrv2-pose-x", or a path to a local model checkpoint.

            If you want to resume training from an interrupted or crashed run, use the
            ``resume_interrupted`` parameter.
        steps:
            The number of training steps.
        batch_size:
            Global batch size. The batch size per device/GPU is inferred from this value
            and the number of devices and nodes.
        num_workers:
            Number of workers for the dataloader per device/GPU. 'auto' automatically
            sets the number of workers based on the available CPU cores.
        devices:
            Number of devices/GPUs for training. 'auto' automatically selects all
            available devices. The device type is determined by the ``accelerator``
            parameter.
        num_nodes:
            Number of nodes for distributed training.
        checkpoint:
            Use this parameter to further fine-tune a model from a previous fine-tuned
            checkpoint. The checkpoint must be a path to a checkpoint file, for example
            "checkpoints/model.ckpt". This will only load the model weights from the
            previous run. All other training state (e.g. optimizer state, epochs) from
            the previous run are not loaded.

            This option is equivalent to setting ``model="<path_to_checkpoint>"``.

            If you want to resume training from an interrupted or crashed run, use the
            ``resume_interrupted`` parameter instead.
        resume_interrupted:
            Set this to True if you want to resume training from an **interrupted or
            crashed** training run. This will pick up exactly where the training left
            off, including the optimizer state and the current step.

            - You must use the same ``out`` directory as the interrupted run.
            - You must **NOT** change any training parameters (e.g., learning rate, batch size, data, etc.).
            - This is intended for continuing the same run without modification.
        overwrite:
            Overwrite the output directory if it already exists. Warning, this might
            overwrite existing files in the directory!
        accelerator:
            Hardware accelerator. Can be one of ['cpu', 'gpu', 'mps', 'auto'].
            'auto' will automatically select the best accelerator available.
        strategy:
            Training strategy. For example 'ddp' or 'auto'. 'auto' automatically
            selects the best strategy available.
        precision:
            Training precision. By default 'auto', which uses 'bf16-mixed' if all
            selected GPUs support bfloat16 in hardware and '32-true' otherwise. Select
            '16-mixed' for mixed 16-bit precision, '32-true' for full 32-bit precision,
            or 'bf16-mixed' for mixed bfloat16 precision.
        float32_matmul_precision:
            Precision for float32 matrix multiplication. Can be one of ['auto',
            'highest', 'high', 'medium']. See https://docs.pytorch.org/docs/stable/generated/torch.set_float32_matmul_precision.html#torch.set_float32_matmul_precision
            for more information.
        seed:
            Random seed for reproducibility.
        logger_args:
            Logger arguments. Either None or a dictionary of logger names to either
            None or a dictionary of logger arguments. None uses the default loggers.
            To disable a logger, set it to None: ``logger_args={"tensorboard": None}``.
            To configure a logger, pass the respective arguments:
            ``logger_args={"mlflow": {"experiment_name": "my_experiment", ...}}``.
        model_args:
            Model training arguments. Either None or a dictionary of model arguments.
        transform_args:
            Transform arguments. Either None or a dictionary of transform arguments.
            The image size and normalization parameters can be set with
            ``transform_args={"image_size": (height, width), "normalize": {"mean": (r, g, b), "std": (r, g, b)}}``
        metric_args:
            Metric arguments. Either None or a dictionary of metric arguments.
            Set ``metric_args={"train": True}`` to also log metrics on training data.
            Set ``metric_args={"classwise": True}`` to log per-class metrics.
            Set ``metric_args={"watch_metric": "val_metric/map"}`` to configure the
            metric used to select the best checkpoint.
        loader_args:
            Arguments for the PyTorch DataLoader. Should only be used in special cases
            as default values are automatically set. Prefer to use the `batch_size` and
            `num_workers` arguments instead. For details, see:
            https://pytorch.org/docs/stable/data.html#torch.utils.data.DataLoader
        save_checkpoint_args:
            Arguments to configure the saving of checkpoints. The checkpoint frequency
            can be set with ``save_checkpoint_args={"save_every_num_steps": 100}``.
        torch_compile_args:
            Arguments to configure model compilation with torch.compile. The arguments
            are directly passed to torch.compile. Model compilation is disabled for most
            models by default. Set ``torch_compile_args={"disable": True}`` to disable
            it if you encounter any issues.
        gradient_accumulation_steps:
            Number of gradient accumulation steps. 'auto' automatically enables
            gradient accumulation when batch_size is smaller than the model's default
            batch size, using ``max(1, default_batch_size // batch_size)`` steps to
            keep the effective batch size and learning rate close to the model defaults.
            Set to 1 to explicitly disable gradient accumulation.
        debug_args:
            Debug configuration dict. `None` disables debugging; keys
            configure individual debug tools. Supported keys are
            ``underflow_overflow`` (detect inf/nan activations and weights via
            forward hooks on all model modules) and ``nancapture`` (capture a
            replayable bad-batch snapshot when parameter gradients become
            non-finite). Reports/captures are written under ``out/debug/``.
            ``underflow_overflow`` cannot be combined with
            ``torch_compile_args={"disable": False}``.
    """
    tracker.track_training_started(
        task_type="keypoint_detection",
        model=model,
        method="ltdetr",
        batch_size=batch_size,
        devices=devices,
        steps=steps,
    )
    return _train_task(config_cls=KeypointDetectionTrainTaskConfig, **locals())


def train_object_detection(
    *,
    out: PathLike,
    data: dict[str, Any] | PathLike,
    model: str,
    steps: int | Literal["auto"] = "auto",
    batch_size: int | Literal["auto"] = "auto",
    num_workers: int | Literal["auto"] = "auto",
    devices: int | str | list[int] = "auto",
    num_nodes: int = 1,
    resume_interrupted: bool = False,
    checkpoint: PathLike | None = None,
    reuse_class_head: bool = False,
    overwrite: bool = False,
    accelerator: str = "auto",
    strategy: str = "auto",
    precision: _PRECISION_INPUT | Literal["auto"] = "auto",
    float32_matmul_precision: Literal["auto", "highest", "high", "medium"] = "auto",
    seed: int = 0,
    logger_args: dict[str, Any] | None = None,
    model_args: dict[str, Any] | None = None,
    transform_args: dict[str, Any] | None = None,
    metric_args: dict[str, Any] | None = None,
    loader_args: dict[str, Any] | None = None,
    save_checkpoint_args: dict[str, Any] | None = None,
    torch_compile_args: dict[str, Any] | None = None,
    gradient_accumulation_steps: int | Literal["auto"] = "auto",
    debug_args: dict[str, Any] | None = None,
) -> None:
    """Train an object detection model.

    See the documentation for more information: https://docs.lightly.ai/train/stable/object_detection.html

        The training process can be monitored with TensorBoard:

    .. code-block:: bash

        tensorboard --logdir out

    After training, the last model checkpoint is saved in the out directory to:
    ``out/checkpoints/last.ckpt`` and also exported to ``out/exported_models/exported_last.pt``.

    Args:
        out:
            The output directory where the model checkpoints and logs are saved.
        data:
            The dataset configuration or path to a YAML file with the configuration.
            See the documentation for more information:
            https://docs.lightly.ai/train/stable/object_detection.html#data
        model:
            The model to train. For example, "dinov3/convnext-tiny-ltdetr-coco",
            "dinov2/vits14-ltdetr", or a path to a local model checkpoint.

            If you want to resume training from an interrupted or crashed run, use the
            ``resume_interrupted`` parameter.
        steps:
            The number of training steps.
        batch_size:
            Global batch size. The batch size per device/GPU is inferred from this value
            and the number of devices and nodes. 'auto' uses the model's default batch
            size divided by ``gradient_accumulation_steps``.
        num_workers:
            Number of workers for the dataloader per device/GPU. 'auto' automatically
            sets the number of workers based on the available CPU cores.
        devices:
            Number of devices/GPUs for training. 'auto' automatically selects all
            available devices. The device type is determined by the ``accelerator``
            parameter.
        num_nodes:
            Number of nodes for distributed training.
        checkpoint:
            Use this parameter to further fine-tune a model from a previous fine-tuned
            checkpoint. The checkpoint must be a path to a checkpoint file, for example
            "checkpoints/model.ckpt". This will only load the model weights from the
            previous run. All other training state (e.g. optimizer state, epochs) from
            the previous run are not loaded.

            This option is equivalent to setting ``model="<path_to_checkpoint>"``.

            If you want to resume training from an interrupted or crashed run, use the
            ``resume_interrupted`` parameter instead.
        reuse_class_head:
            Deprecated. Now the model will reuse the classification head by default only when the num_classes
            in the data config matches that in the checkpoint. Otherwise, the classification head will be re-initialized.
        resume_interrupted:
            Set this to True if you want to resume training from an **interrupted or
            crashed** training run. This will pick up exactly where the training left
            off, including the optimizer state and the current step.

            - You must use the same ``out`` directory as the interrupted run.
            - You must **NOT** change any training parameters (e.g., learning rate, batch size, data, etc.).
            - This is intended for continuing the same run without modification.
        overwrite:
            Overwrite the output directory if it already exists. Warning, this might
            overwrite existing files in the directory!
        accelerator:
            Hardware accelerator. Can be one of ['cpu', 'gpu', 'mps', 'auto'].
            'auto' will automatically select the best accelerator available.
        strategy:
            Training strategy. For example 'ddp' or 'auto'. 'auto' automatically
            selects the best strategy available.
        precision:
            Training precision. By default 'auto', which uses 'bf16-mixed' if all
            selected GPUs support bfloat16 in hardware and '32-true' otherwise. Select
            '16-mixed' for mixed 16-bit precision, '32-true' for full 32-bit precision,
            or 'bf16-mixed' for mixed bfloat16 precision.
        float32_matmul_precision:
            Precision for float32 matrix multiplication. Can be one of ['auto',
            'highest', 'high', 'medium']. See https://docs.pytorch.org/docs/stable/generated/torch.set_float32_matmul_precision.html#torch.set_float32_matmul_precision
            for more information.
        seed:
            Random seed for reproducibility.
        logger_args:
            Logger arguments. Either None or a dictionary of logger names to either
            None or a dictionary of logger arguments. None uses the default loggers.
            To disable a logger, set it to None: ``logger_args={"tensorboard": None}``.
            To configure a logger, pass the respective arguments:
            ``logger_args={"mlflow": {"experiment_name": "my_experiment", ...}}``.
            See https://docs.lightly.ai/train/stable/semantic_segmentation.html#logging
            for more information.
        model_args:
            Model training arguments. Either None or a dictionary of model arguments.
        transform_args:
            Transform arguments. Either None or a dictionary of transform arguments.
            The image size and normalization parameters can be set with
            ``transform_args={"image_size": (height, width), "normalize": {"mean": (r, g, b), "std": (r, g, b)}}``
        metric_args:
            Metric arguments. Either None or a dictionary of metric arguments.
            Set ``metric_args={"train": True}`` to also log metrics on training data.
            Set ``metric_args={"classwise": True}`` to log per-class metrics.
            Set ``metric_args={"watch_metric": "val_metric/map"}`` to configure the
            metric used to select the best checkpoint.
        loader_args:
            Arguments for the PyTorch DataLoader. Should only be used in special cases
            as default values are automatically set. Prefer to use the `batch_size` and
            `num_workers` arguments instead. For details, see:
            https://pytorch.org/docs/stable/data.html#torch.utils.data.DataLoader
        save_checkpoint_args:
            Arguments to configure the saving of checkpoints. The checkpoint frequency
            can be set with ``save_checkpoint_args={"save_every_num_steps": 100}``.
        torch_compile_args:
            Arguments to configure model compilation with torch.compile. The arguments
            are directly passed to torch.compile. Model compilation is disabled for most
            models by default. Set ``torch_compile_args={"disable": True}`` to disable
            it if you encounter any issues.
        gradient_accumulation_steps:
            Number of gradient accumulation steps. 'auto' automatically enables
            gradient accumulation when batch_size is smaller than the model's default
            batch size, using ``max(1, default_batch_size // batch_size)`` steps to
            keep the effective batch size and learning rate close to the model defaults.
            Set to 1 to explicitly disable gradient accumulation. To reduce memory
            usage, either increase this value or decrease ``batch_size`` and leave the
            other one on 'auto'.
        debug_args:
            Debug configuration dict. `None` disables debugging; keys
            configure individual debug tools. Supported keys are
            ``underflow_overflow`` (detect inf/nan activations and weights via
            forward hooks on all model modules) and ``nancapture`` (capture a
            replayable bad-batch snapshot when parameter gradients become
            non-finite). Reports/captures are written under ``out/debug/``.
            ``underflow_overflow`` cannot be combined with
            ``torch_compile_args={"disable": False}``.
    """
    tracker.track_training_started(
        task_type="object_detection",
        model=model,
        method="ltdetr",
        batch_size=batch_size,
        devices=devices,
        steps=steps,
    )
    return _train_task(config_cls=ObjectDetectionTrainTaskConfig, **locals())


def train_oriented_object_detection(
    *,
    out: PathLike,
    data: dict[str, Any] | PathLike,
    model: str,
    steps: int | Literal["auto"] = "auto",
    batch_size: int | Literal["auto"] = "auto",
    num_workers: int | Literal["auto"] = "auto",
    devices: int | str | list[int] = "auto",
    num_nodes: int = 1,
    resume_interrupted: bool = False,
    checkpoint: PathLike | None = None,
    overwrite: bool = False,
    accelerator: str = "auto",
    strategy: str = "auto",
    precision: _PRECISION_INPUT | Literal["auto"] = "auto",
    float32_matmul_precision: Literal["auto", "highest", "high", "medium"] = "auto",
    seed: int = 0,
    logger_args: dict[str, Any] | None = None,
    model_args: dict[str, Any] | None = None,
    transform_args: dict[str, Any] | None = None,
    metric_args: dict[str, Any] | None = None,
    loader_args: dict[str, Any] | None = None,
    save_checkpoint_args: dict[str, Any] | None = None,
    torch_compile_args: dict[str, Any] | None = None,
    gradient_accumulation_steps: int | Literal["auto"] = "auto",
    debug_args: dict[str, Any] | None = None,
) -> None:
    """Train an oriented object detection model.

    The training process can be monitored with TensorBoard:

    .. code-block:: bash

        tensorboard --logdir out

    After training, the last model checkpoint is saved in the out directory to:
    ``out/checkpoints/last.ckpt`` and also exported to ``out/exported_models/exported_last.pt``.

    Args:
        out:
            The output directory where the model checkpoints and logs are saved.
        data:
            The dataset configuration or path to a YAML file with the configuration.
            Supports the YOLO oriented bounding box format. For example:

            .. code-block:: python

                data = {
                    "path": "my_data_dir",
                    "train": "images/train",
                    "val": "images/val",
                    "names": {0: "plane", 1: "ship"},
                }

        model:
            The model to train. For example, "dinov3/vitl16-sat493m-ltdetr-obb", or a path
            to a local model checkpoint.

            If you want to resume training from an interrupted or crashed run, use the
            ``resume_interrupted`` parameter.
        steps:
            The number of training steps.
        batch_size:
            Global batch size. The batch size per device/GPU is inferred from this value
            and the number of devices and nodes.
        num_workers:
            Number of workers for the dataloader per device/GPU. 'auto' automatically
            sets the number of workers based on the available CPU cores.
        devices:
            Number of devices/GPUs for training. 'auto' automatically selects all
            available devices. The device type is determined by the ``accelerator``
            parameter.
        num_nodes:
            Number of nodes for distributed training.
        checkpoint:
            Use this parameter to further fine-tune a model from a previous fine-tuned
            checkpoint. The checkpoint must be a path to a checkpoint file, for example
            "checkpoints/model.ckpt". This will only load the model weights from the
            previous run. All other training state (e.g. optimizer state, epochs) from
            the previous run are not loaded.

            This option is equivalent to setting ``model="<path_to_checkpoint>"``.

            If you want to resume training from an interrupted or crashed run, use the
            ``resume_interrupted`` parameter instead.
        resume_interrupted:
            Set this to True if you want to resume training from an **interrupted or
            crashed** training run. This will pick up exactly where the training left
            off, including the optimizer state and the current step.

            - You must use the same ``out`` directory as the interrupted run.
            - You must **NOT** change any training parameters (e.g., learning rate, batch size, data, etc.).
            - This is intended for continuing the same run without modification.
        overwrite:
            Overwrite the output directory if it already exists. Warning, this might
            overwrite existing files in the directory!
        accelerator:
            Hardware accelerator. Can be one of ['cpu', 'gpu', 'mps', 'auto'].
            'auto' will automatically select the best accelerator available.
        strategy:
            Training strategy. For example 'ddp' or 'auto'. 'auto' automatically
            selects the best strategy available.
        precision:
            Training precision. By default 'auto', which uses 'bf16-mixed' if all
            selected GPUs support bfloat16 in hardware and '32-true' otherwise. Select
            '16-mixed' for mixed 16-bit precision, '32-true' for full 32-bit precision,
            or 'bf16-mixed' for mixed bfloat16 precision.
        float32_matmul_precision:
            Precision for float32 matrix multiplication. Can be one of ['auto',
            'highest', 'high', 'medium']. See https://docs.pytorch.org/docs/stable/generated/torch.set_float32_matmul_precision.html#torch.set_float32_matmul_precision
            for more information.
        seed:
            Random seed for reproducibility.
        logger_args:
            Logger arguments. Either None or a dictionary of logger names to either
            None or a dictionary of logger arguments. None uses the default loggers.
            To disable a logger, set it to None: ``logger_args={"tensorboard": None}``.
            To configure a logger, pass the respective arguments:
            ``logger_args={"mlflow": {"experiment_name": "my_experiment", ...}}``.
        model_args:
            Model training arguments. Either None or a dictionary of model arguments.
        transform_args:
            Transform arguments. Either None or a dictionary of transform arguments.
            The image size and normalization parameters can be set with
            ``transform_args={"image_size": (height, width), "normalize": {"mean": (r, g, b), "std": (r, g, b)}}``
        metric_args:
            Metric arguments. Either None or a dictionary of metric arguments.
            Set ``metric_args={"train": True}`` to also log metrics on training data.
            Set ``metric_args={"classwise": True}`` to log per-class metrics.
            Set ``metric_args={"watch_metric": "val_metric/map"}`` to configure the
            metric used to select the best checkpoint.
        loader_args:
            Arguments for the PyTorch DataLoader. Should only be used in special cases
            as default values are automatically set. Prefer to use the `batch_size` and
            `num_workers` arguments instead. For details, see:
            https://pytorch.org/docs/stable/data.html#torch.utils.data.DataLoader
        save_checkpoint_args:
            Arguments to configure the saving of checkpoints. The checkpoint frequency
            can be set with ``save_checkpoint_args={"save_every_num_steps": 100}``.
        torch_compile_args:
            Arguments to configure model compilation with torch.compile. The arguments
            are directly passed to torch.compile. Model compilation is disabled for most
            models by default. Set ``torch_compile_args={"disable": True}`` to disable
            it if you encounter any issues.
        gradient_accumulation_steps:
            Number of gradient accumulation steps. 'auto' automatically enables
            gradient accumulation when batch_size is smaller than the model's default
            batch size, using ``max(1, default_batch_size // batch_size)`` steps to
            keep the effective batch size and learning rate close to the model defaults.
            Set to 1 to explicitly disable gradient accumulation.
        debug_args:
            Debug configuration dict. `None` disables debugging; keys
            configure individual debug tools. Supported keys are
            ``underflow_overflow`` (detect inf/nan activations and weights via
            forward hooks on all model modules) and ``nancapture`` (capture a
            replayable bad-batch snapshot when parameter gradients become
            non-finite). Reports/captures are written under ``out/debug/``.
            ``underflow_overflow`` cannot be combined with
            ``torch_compile_args={"disable": False}``.
    """
    tracker.track_training_started(
        task_type="oriented_object_detection",
        model=model,
        method="ltdetr",
        batch_size=batch_size,
        devices=devices,
        steps=steps,
    )
    return _train_task(config_cls=OrientedObjectDetectionTrainTaskConfig, **locals())


def train_panoptic_segmentation(
    *,
    out: PathLike,
    data: dict[str, Any] | PathLike,
    model: str,
    steps: int | Literal["auto"] = "auto",
    batch_size: int | Literal["auto"] = "auto",
    num_workers: int | Literal["auto"] = "auto",
    devices: int | str | list[int] = "auto",
    num_nodes: int = 1,
    resume_interrupted: bool = False,
    checkpoint: PathLike | None = None,
    reuse_class_head: bool = False,
    overwrite: bool = False,
    accelerator: str = "auto",
    strategy: str = "auto",
    precision: _PRECISION_INPUT | Literal["auto"] = "auto",
    float32_matmul_precision: Literal["auto", "highest", "high", "medium"] = "auto",
    seed: int = 0,
    logger_args: dict[str, Any] | None = None,
    model_args: dict[str, Any] | None = None,
    transform_args: dict[str, Any] | None = None,
    metric_args: dict[str, Any] | None = None,
    loader_args: dict[str, Any] | None = None,
    save_checkpoint_args: dict[str, Any] | None = None,
    torch_compile_args: dict[str, Any] | None = None,
    gradient_accumulation_steps: int | Literal["auto"] = "auto",
    debug_args: dict[str, Any] | None = None,
) -> None:
    """Train a panoptic segmentation model.

    See the documentation for more information: https://docs.lightly.ai/train/stable/panoptic_segmentation.html

        The training process can be monitored with TensorBoard:

    .. code-block:: bash

        tensorboard --logdir out

    After training, the last model checkpoint is saved in the out directory to:
    ``out/checkpoints/last.ckpt`` and also exported to ``out/exported_models/exported_last.pt``.

    Args:
        out:
            The output directory where the model checkpoints and logs are saved.
        data:
            The dataset configuration or path to a YAML file with the configuration.
            See the documentation for more information:
            https://docs.lightly.ai/train/stable/panoptic_segmentation.html#data
        model:
            The model to train. For example "dinov3/vits16-eomt-coco" or a path to a
            local model checkpoint.

            If you want to resume training from an interrupted or crashed run, use the
            ``resume_interrupted`` parameter.
        steps:
            The number of training steps.
        batch_size:
            Global batch size. The batch size per device/GPU is inferred from this value
            and the number of devices and nodes. 'auto' uses the model's default batch
            size divided by ``gradient_accumulation_steps``.
        num_workers:
            Number of workers for the dataloader per device/GPU. 'auto' automatically
            sets the number of workers based on the available CPU cores.
        devices:
            Number of devices/GPUs for training. 'auto' automatically selects all
            available devices. The device type is determined by the ``accelerator``
            parameter.
        num_nodes:
            Number of nodes for distributed training.
        checkpoint:
            Use this parameter to further fine-tune a model from a previous fine-tuned
            checkpoint. The checkpoint must be a path to a checkpoint file, for example
            "checkpoints/model.ckpt". This will only load the model weights from the
            previous run. All other training state (e.g. optimizer state, epochs) from
            the previous run are not loaded.

            This option is equivalent to setting ``model="<path_to_checkpoint>"``.

            If you want to resume training from an interrupted or crashed run, use the
            ``resume_interrupted`` parameter instead.
        reuse_class_head:
            Set this to True if you want to keep the class head from the provided
            checkpoint. The default behavior removes the class head before loading so
            that a new head can be initialized for the current task.
        resume_interrupted:
            Set this to True if you want to resume training from an **interrupted or
            crashed** training run. This will pick up exactly where the training left
            off, including the optimizer state and the current step.

            - You must use the same ``out`` directory as the interrupted run.
            - You must **NOT** change any training parameters (e.g., learning rate, batch size, data, etc.).
            - This is intended for continuing the same run without modification.
        overwrite:
            Overwrite the output directory if it already exists. Warning, this might
            overwrite existing files in the directory!
        accelerator:
            Hardware accelerator. Can be one of ['cpu', 'gpu', 'mps', 'auto'].
            'auto' will automatically select the best accelerator available.
        strategy:
            Training strategy. For example 'ddp' or 'auto'. 'auto' automatically
            selects the best strategy available.
        precision:
            Training precision. By default 'auto', which uses 'bf16-mixed' if all
            selected GPUs support bfloat16 in hardware and '32-true' otherwise. Select
            '16-mixed' for mixed 16-bit precision, '32-true' for full 32-bit precision,
            or 'bf16-mixed' for mixed bfloat16 precision.
        float32_matmul_precision:
            Precision for float32 matrix multiplication. Can be one of ['auto',
            'highest', 'high', 'medium']. See https://docs.pytorch.org/docs/stable/generated/torch.set_float32_matmul_precision.html#torch.set_float32_matmul_precision
            for more information.
        seed:
            Random seed for reproducibility.
        logger_args:
            Logger arguments. Either None or a dictionary of logger names to either
            None or a dictionary of logger arguments. None uses the default loggers.
            To disable a logger, set it to None: ``logger_args={"tensorboard": None}``.
            To configure a logger, pass the respective arguments:
            ``logger_args={"mlflow": {"experiment_name": "my_experiment", ...}}``.
            See https://docs.lightly.ai/train/stable/panoptic_segmentation.html#logging
            for more information.
        model_args:
            Model training arguments. Either None or a dictionary of model arguments.
        transform_args:
            Transform arguments. Either None or a dictionary of transform arguments.
            The image size and normalization parameters can be set with
            ``transform_args={"image_size": (height, width), "normalize": {"mean": (r, g, b), "std": (r, g, b)}}``
        metric_args:
            Metric arguments. Either None or a dictionary of metric arguments.
            Set ``metric_args={"train": True}`` to also log metrics on training data.
            Set ``metric_args={"classwise": True}`` to log per-class metrics.
            Set ``metric_args={"watch_metric": "val_metric/pq"}`` to configure the
            metric used to select the best checkpoint.
        loader_args:
            Arguments for the PyTorch DataLoader. Should only be used in special cases
            as default values are automatically set. Prefer to use the `batch_size` and
            `num_workers` arguments instead. For details, see:
            https://pytorch.org/docs/stable/data.html#torch.utils.data.DataLoader
        save_checkpoint_args:
            Arguments to configure the saving of checkpoints. The checkpoint frequency
            can be set with ``save_checkpoint_args={"save_every_num_steps": 100}``.
        torch_compile_args:
            Arguments to configure model compilation with torch.compile. The arguments
            are directly passed to torch.compile. Model compilation is disabled for most
            models by default. Set ``torch_compile_args={"disable": True}`` to disable
            it if you encounter any issues.
        gradient_accumulation_steps:
            Number of gradient accumulation steps. 'auto' automatically enables
            gradient accumulation when batch_size is smaller than the model's default
            batch size, using ``max(1, default_batch_size // batch_size)`` steps to
            keep the effective batch size and learning rate close to the model defaults.
            Set to 1 to explicitly disable gradient accumulation. To reduce memory
            usage, either increase this value or decrease ``batch_size`` and leave the
            other one on 'auto'.
        debug_args:
            Debug configuration dict. `None` disables debugging; keys
            configure individual debug tools. Supported keys are
            ``underflow_overflow`` (detect inf/nan activations and weights via
            forward hooks on all model modules) and ``nancapture`` (capture a
            replayable bad-batch snapshot when parameter gradients become
            non-finite). Reports/captures are written under ``out/debug/``.
            ``underflow_overflow`` cannot be combined with
            ``torch_compile_args={"disable": False}``.
    """
    tracker.track_training_started(
        task_type="panoptic_segmentation",
        model=model,
        method="eomt",
        batch_size=batch_size,
        devices=devices,
        steps=steps,
    )
    return _train_task(config_cls=PanopticSegmentationTrainTaskConfig, **locals())


def train_semantic_segmentation(
    *,
    out: PathLike,
    data: dict[str, Any] | PathLike,
    model: str,
    steps: int | Literal["auto"] = "auto",
    batch_size: int | Literal["auto"] = "auto",
    num_workers: int | Literal["auto"] = "auto",
    devices: int | str | list[int] = "auto",
    num_nodes: int = 1,
    resume_interrupted: bool = False,
    checkpoint: PathLike | None = None,
    reuse_class_head: bool = False,
    overwrite: bool = False,
    accelerator: str = "auto",
    strategy: str = "auto",
    precision: _PRECISION_INPUT | Literal["auto"] = "auto",
    float32_matmul_precision: Literal["auto", "highest", "high", "medium"] = "auto",
    seed: int = 0,
    logger_args: dict[str, Any] | None = None,
    model_args: dict[str, Any] | None = None,
    transform_args: dict[str, Any] | None = None,
    metric_args: dict[str, Any] | None = None,
    loader_args: dict[str, Any] | None = None,
    save_checkpoint_args: dict[str, Any] | None = None,
    torch_compile_args: dict[str, Any] | None = None,
    gradient_accumulation_steps: int | Literal["auto"] = "auto",
    debug_args: dict[str, Any] | None = None,
) -> None:
    """Train a semantic segmentation model.

    See the documentation for more information: https://docs.lightly.ai/train/stable/semantic_segmentation.html

        The training process can be monitored with TensorBoard:

    .. code-block:: bash

        tensorboard --logdir out

    After training, the last model checkpoint is saved in the out directory to:
    ``out/checkpoints/last.ckpt`` and also exported to ``out/exported_models/exported_last.pt``.

    Args:
        out:
            The output directory where the model checkpoints and logs are saved.
        data:
            The dataset configuration or path to a YAML file with the configuration.
            See the documentation for more information:
            https://docs.lightly.ai/train/stable/semantic_segmentation.html#data
        model:
            The model to train. For example, "dinov2/vits14-eomt",
            "dinov3/vits16-eomt-coco", or a path to a local model checkpoint.

            If you want to resume training from an interrupted or crashed run, use the
            ``resume_interrupted`` parameter.
        steps:
            The number of training steps.
        batch_size:
            Global batch size. The batch size per device/GPU is inferred from this value
            and the number of devices and nodes. 'auto' uses the model's default batch
            size divided by ``gradient_accumulation_steps``.
        num_workers:
            Number of workers for the dataloader per device/GPU. 'auto' automatically
            sets the number of workers based on the available CPU cores.
        devices:
            Number of devices/GPUs for training. 'auto' automatically selects all
            available devices. The device type is determined by the ``accelerator``
            parameter.
        num_nodes:
            Number of nodes for distributed training.
        checkpoint:
            Use this parameter to further fine-tune a model from a previous fine-tuned
            checkpoint. The checkpoint must be a path to a checkpoint file, for example
            "checkpoints/model.ckpt". This will only load the model weights from the
            previous run. All other training state (e.g. optimizer state, epochs) from
            the previous run are not loaded.

            This option is equivalent to setting ``model="<path_to_checkpoint>"``.

            If you want to resume training from an interrupted or crashed run, use the
            ``resume_interrupted`` parameter instead.
        reuse_class_head:
            Deprecated. Now the model will reuse the classification head by default only when the num_classes
            in the data config matches that in the checkpoint. Otherwise, the classification head will be re-initialized.
        resume_interrupted:
            Set this to True if you want to resume training from an **interrupted or
            crashed** training run. This will pick up exactly where the training left
            off, including the optimizer state and the current step.

            - You must use the same ``out`` directory as the interrupted run.
            - You must **NOT** change any training parameters (e.g., learning rate, batch size, data, etc.).
            - This is intended for continuing the same run without modification.
        overwrite:
            Overwrite the output directory if it already exists. Warning, this might
            overwrite existing files in the directory!
        accelerator:
            Hardware accelerator. Can be one of ['cpu', 'gpu', 'mps', 'auto'].
            'auto' will automatically select the best accelerator available.
        strategy:
            Training strategy. For example 'ddp' or 'auto'. 'auto' automatically
            selects the best strategy available.
        precision:
            Training precision. By default 'auto', which uses 'bf16-mixed' if all
            selected GPUs support bfloat16 in hardware and '32-true' otherwise. Select
            '16-mixed' for mixed 16-bit precision, '32-true' for full 32-bit precision,
            or 'bf16-mixed' for mixed bfloat16 precision.
        float32_matmul_precision:
            Precision for float32 matrix multiplication. Can be one of ['auto',
            'highest', 'high', 'medium']. See https://docs.pytorch.org/docs/stable/generated/torch.set_float32_matmul_precision.html#torch.set_float32_matmul_precision
            for more information.
        seed:
            Random seed for reproducibility.
        logger_args:
            Logger arguments. Either None or a dictionary of logger names to either
            None or a dictionary of logger arguments. None uses the default loggers.
            To disable a logger, set it to None: ``logger_args={"tensorboard": None}``.
            To configure a logger, pass the respective arguments:
            ``logger_args={"mlflow": {"experiment_name": "my_experiment", ...}}``.
            See https://docs.lightly.ai/train/stable/semantic_segmentation.html#logging
            for more information.
        model_args:
            Model training arguments. Either None or a dictionary of model arguments.
        transform_args:
            Transform arguments. Either None or a dictionary of transform arguments.
            The image size and normalization parameters can be set with
            ``transform_args={"image_size": (height, width), "normalize": {"mean": (r, g, b), "std": (r, g, b)}}``
        metric_args:
            Metric arguments. Either None or a dictionary of metric arguments.
            Set ``metric_args={"train": True}`` to also log metrics on training data.
            Set ``metric_args={"classwise": True}`` to log per-class metrics.
            Set ``metric_args={"watch_metric": "val_metric/miou"}`` to configure the
            metric used to select the best checkpoint.
        loader_args:
            Arguments for the PyTorch DataLoader. Should only be used in special cases
            as default values are automatically set. Prefer to use the `batch_size` and
            `num_workers` arguments instead. For details, see:
            https://pytorch.org/docs/stable/data.html#torch.utils.data.DataLoader
        save_checkpoint_args:
            Arguments to configure the saving of checkpoints. The checkpoint frequency
            can be set with ``save_checkpoint_args={"save_every_num_steps": 100}``.
        torch_compile_args:
            Arguments to configure model compilation with torch.compile. The arguments
            are directly passed to torch.compile. Model compilation is disabled for most
            models by default. Set ``torch_compile_args={"disable": True}`` to disable
            it if you encounter any issues.
        gradient_accumulation_steps:
            Number of gradient accumulation steps. 'auto' automatically enables
            gradient accumulation when batch_size is smaller than the model's default
            batch size, using ``max(1, default_batch_size // batch_size)`` steps to
            keep the effective batch size and learning rate close to the model defaults.
            Set to 1 to explicitly disable gradient accumulation. To reduce memory
            usage, either increase this value or decrease ``batch_size`` and leave the
            other one on 'auto'.
        debug_args:
            Debug configuration dict. `None` disables debugging; keys
            configure individual debug tools. Supported keys are
            ``underflow_overflow`` (detect inf/nan activations and weights via
            forward hooks on all model modules) and ``nancapture`` (capture a
            replayable bad-batch snapshot when parameter gradients become
            non-finite). Reports/captures are written under ``out/debug/``.
            ``underflow_overflow`` cannot be combined with
            ``torch_compile_args={"disable": False}``.
    """
    tracker.track_training_started(
        task_type="semantic_segmentation",
        model=model,
        method="eomt",
        batch_size=batch_size,
        devices=devices,
        steps=steps,
    )
    return _train_task(config_cls=SemanticSegmentationTrainTaskConfig, **locals())


def train_semantic_segmentation_multihead(
    *,
    out: PathLike,
    data: dict[str, Any] | PathLike,
    model: str,
    steps: int | Literal["auto"] = "auto",
    batch_size: int | Literal["auto"] = "auto",
    num_workers: int | Literal["auto"] = "auto",
    devices: int | str | list[int] = "auto",
    num_nodes: int = 1,
    resume_interrupted: bool = False,
    checkpoint: PathLike | None = None,
    overwrite: bool = False,
    accelerator: str = "auto",
    strategy: str = "auto",
    precision: _PRECISION_INPUT | Literal["auto"] = "auto",
    float32_matmul_precision: Literal["auto", "highest", "high", "medium"] = "auto",
    seed: int = 0,
    logger_args: dict[str, Any] | None = None,
    model_args: dict[str, Any] | None = None,
    transform_args: dict[str, Any] | None = None,
    metric_args: dict[str, Any] | None = None,
    loader_args: dict[str, Any] | None = None,
    save_checkpoint_args: dict[str, Any] | None = None,
    torch_compile_args: dict[str, Any] | None = None,
    gradient_accumulation_steps: int | Literal["auto"] = "auto",
    debug_args: dict[str, Any] | None = None,
) -> None:
    """Train a multi-head semantic segmentation model.

    This function trains multiple semantic segmentation heads simultaneously with
    different learning rates, allowing you to experiment with different hyperparameters
    in a single training run. Each head is trained independently on the same features.

    The training process can be monitored with TensorBoard:

    .. code-block:: bash

        tensorboard --logdir out

    After training, the last model checkpoint is saved in the out directory to:
    ``out/checkpoints/last.ckpt`` and also exported to ``out/exported_models/exported_last.pt``.

    Args:
        out:
            The output directory where the model checkpoints and logs are saved.
        data:
            The dataset configuration or path to a YAML file with the configuration.
        model:
            The model to train. For example, "dinov2/vits14", or a path to a local
            model checkpoint.
        steps:
            The number of training steps.
        batch_size:
            Global batch size. The batch size per device/GPU is inferred from this value
            and the number of devices and nodes. 'auto' uses the model's default batch
            size divided by ``gradient_accumulation_steps``.
        num_workers:
            Number of workers for the dataloader per device/GPU. 'auto' automatically
            sets the number of workers based on the available CPU cores.
        devices:
            Number of devices/GPUs for training. 'auto' automatically selects all
            available devices. The device type is determined by the ``accelerator``
            parameter.
        num_nodes:
            Number of nodes for distributed training.
        checkpoint:
            Use this parameter to further fine-tune a model from a previous fine-tuned
            checkpoint.
        resume_interrupted:
            Set this to True if you want to resume training from an interrupted or
            crashed training run.
        overwrite:
            Overwrite the output directory if it already exists.
        accelerator:
            Hardware accelerator. Can be one of ['cpu', 'gpu', 'mps', 'auto'].
        strategy:
            Training strategy. For example 'ddp' or 'auto'.
        precision:
            Training precision. By default 'auto', which uses 'bf16-mixed' if all
            selected GPUs support bfloat16 in hardware and '32-true' otherwise. Select
            '16-mixed' for mixed 16-bit precision, '32-true' for full 32-bit precision,
            or 'bf16-mixed' for mixed bfloat16 precision.
        float32_matmul_precision:
            Precision for float32 matrix multiplication.
        seed:
            Random seed for reproducibility.
        logger_args:
            Logger arguments.
        model_args:
            Model training arguments. Use ``model_args={"lr": [0.001, 0.01, 0.1]}``
            to train with multiple learning rates.
        transform_args:
            Transform arguments.
        metric_args:
            Metric arguments. Either None or a dictionary of metric arguments.
            Set ``metric_args={"train": True}`` to also log metrics on training data.
            Set ``metric_args={"classwise": True}`` to log per-class metrics.
            Set ``metric_args={"watch_metric": "val_metric/miou"}`` to configure the
            metric used to select the best checkpoint.
        loader_args:
            Arguments for the PyTorch DataLoader.
        save_checkpoint_args:
            Arguments to configure the saving of checkpoints. The checkpoint frequency
            can be set with ``save_checkpoint_args={"save_every_num_steps": 100}``.
        torch_compile_args:
            Arguments to configure model compilation with torch.compile. The arguments
            are directly passed to torch.compile. Model compilation is disabled for most
            models by default. Set ``torch_compile_args={"disable": True}`` to disable
            it if you encounter any issues.
        gradient_accumulation_steps:
            Number of gradient accumulation steps. 'auto' automatically enables
            gradient accumulation when batch_size is smaller than the model's default
            batch size, using ``max(1, default_batch_size // batch_size)`` steps to
            keep the effective batch size and learning rate close to the model defaults.
            Set to 1 to explicitly disable gradient accumulation. To reduce memory
            usage, either increase this value or decrease ``batch_size`` and leave the
            other one on 'auto'.
        debug_args:
            Debug configuration dict. `None` disables debugging; keys
            configure individual debug tools. Supported keys are
            ``underflow_overflow`` (detect inf/nan activations and weights via
            forward hooks on all model modules) and ``nancapture`` (capture a
            replayable bad-batch snapshot when parameter gradients become
            non-finite). Reports/captures are written under ``out/debug/``.
            ``underflow_overflow`` cannot be combined with
            ``torch_compile_args={"disable": False}``.
    """
    tracker.track_training_started(
        task_type="semantic_segmentation_multihead",
        model=model,
        method="linear",
        batch_size=batch_size,
        devices=devices,
        steps=steps,
    )
    return _train_task(
        config_cls=SemanticSegmentationMultiheadTrainTaskConfig, **locals()
    )


def _train_task(
    *,
    config_cls: type[TrainTaskConfig],
    out: PathLike,
    data: dict[str, Any] | PathLike,
    model: str,
    steps: int | Literal["auto"] = "auto",
    batch_size: int | Literal["auto"] = "auto",
    num_workers: int | Literal["auto"] = "auto",
    devices: int | str | list[int] = "auto",
    num_nodes: int = 1,
    resume_interrupted: bool = False,
    checkpoint: PathLike | None = None,
    reuse_class_head: bool = False,
    overwrite: bool = False,
    accelerator: str = "auto",
    strategy: str = "auto",
    precision: _PRECISION_INPUT | Literal["auto"] = "auto",
    float32_matmul_precision: Literal["auto", "highest", "high", "medium"] = "auto",
    seed: int = 0,
    logger_args: dict[str, Any] | None = None,
    model_args: dict[str, Any] | None = None,
    transform_args: dict[str, Any] | None = None,
    metric_args: dict[str, Any] | None = None,
    loader_args: dict[str, Any] | None = None,
    save_checkpoint_args: dict[str, Any] | None = None,
    torch_compile_args: dict[str, Any] | None = None,
    gradient_accumulation_steps: int | Literal["auto"] = "auto",
    debug_args: dict[str, Any] | None = None,
) -> None:
    kwargs = locals()
    kwargs.pop("config_cls")
    config = validate.pydantic_model_validate(config_cls, kwargs)
    _train_task_from_config(config=config)


def _raise_if_torchmetrics_unsupported() -> None:
    """Fails early if the installed torchmetrics version is too old for task metrics.

    Without this check, training fails much later with a confusing TypeError about
    unexpected keyword arguments once the metrics are instantiated.
    """
    if TORCHMETRICS_GEQ_1_5:
        return

    try:
        from torchmetrics import __version__ as torchmetrics_version

        found = f"Found torchmetrics {torchmetrics_version}."
    except ImportError:
        found = "torchmetrics is not installed."

    raise LightlyTrainError(
        f"Fine-tuning requires {TORCHMETRICS_GEQ_1_5.requirement}. {found} This "
        "usually happens when SuperGradients is installed, as it requires "
        "torchmetrics==0.8. Install a newer version with "
        f"`pip install '{TORCHMETRICS_GEQ_1_5.requirement}'` or uninstall "
        "SuperGradients."
    )


def _train_task_from_config(config: TrainTaskConfig) -> None:
    _raise_if_torchmetrics_unsupported()
    initial_config = config.model_dump()
    is_auto_precision = config.precision == "auto"
    precision = helpers.get_precision(
        precision=config.precision,
        accelerator=config.accelerator,
        devices=config.devices,
    )
    # NOTE(Guarin, 07/25): We add callbacks and loggers later to fabric because we first
    # have to initialize the output directory and some other things. Fabric doesn't
    # expose a method to add callbacks and loggers later but it should be safe to do
    # so anyways.
    # TODO(Guarin, 07/25): Validate and initialize arguments passed to Fabric properly.
    fabric = Fabric(
        accelerator=config.accelerator,
        strategy=config.strategy,
        devices=config.devices,
        num_nodes=config.num_nodes,
        precision=precision,
    )
    fabric.launch()
    if is_auto_precision:
        helpers.raise_if_auto_precision_differs(fabric=fabric, precision=precision)
    config.accelerator = fabric.accelerator
    config.strategy = fabric.strategy
    # TODO(Guarin, 07/25): Figure out how to retrieve devices from fabric.
    if config.devices == "auto":
        config.devices = fabric.world_size // config.num_nodes
    config.precision = fabric.strategy.precision.precision

    out_dir = helpers.get_out_dir(
        fabric=fabric,
        out=config.out,
        resume_interrupted=config.resume_interrupted,
        overwrite=config.overwrite,
    )

    # Set up logging.
    _warnings.filter_train_warnings()
    _logging.set_up_console_logging()
    _logging.set_up_file_logging(out_dir / "train.log")
    _logging.set_up_filters()
    logger.info(f"Args: {helpers.pretty_format_args(args=initial_config)}")
    if is_auto_precision:
        logger.info(f"Selected precision '{precision}' based on the hardware.")
    if config.reuse_class_head:
        logger.warning(
            "You've set `reuse_class_head=True`. It has been deprecated and will be \
            removed in future versions. Now the model will reuse the classification head \
            by default only when the num_classes in the data config matches that in the \
            checkpoint. Otherwise, the classification head will be re-initialized."
        )

    logger.info(f"Using output directory: '{out_dir}")

    # Log system information.
    system_information = _system.get_system_information()
    _system.log_system_information(system_information=system_information)

    trained_steps = 0
    if config.resume_interrupted:
        ckpt_path = helpers.get_checkpoint_path(out_dir, best_or_last="last")
        if ckpt_path.exists():
            # The checkpoint contains the index of the last step.
            trained_steps = (
                _torch_helpers.load_checkpoint_metadata(ckpt_path)["step"] + 1
            )
    seed = common_helpers.get_global_seed(seed=config.seed, trained_steps=trained_steps)
    fabric.seed_everything(seed=seed, workers=True)
    _torch_helpers.set_warn_on_accumulate_grad_stream_mismatch(False)

    config.float32_matmul_precision = (
        _float32_matmul_precision.get_float32_matmul_precision(
            float32_matmul_precision=config.float32_matmul_precision,
        )
    )

    data_arg_helpers.resolve_data_paths(config.data)

    config.save_checkpoint_args = helpers.get_save_checkpoint_args(
        checkpoint_args=config.save_checkpoint_args,
        data_args=config.data,
    )

    checkpoint, checkpoint_path, config.model, model_init_args = (
        helpers.load_checkpoint(
            fabric=fabric,
            out_dir=out_dir,
            resume_interrupted=config.resume_interrupted,
            model=config.model,
            checkpoint=config.checkpoint,
            task=config.task,
        )
    )

    train_model_cls = helpers.get_train_model_cls(
        model_name=config.model,
        task=config.task,
    )

    model_init_args = {} if model_init_args is None else model_init_args
    if "model_name" not in model_init_args:
        model_init_args["model_name"] = config.model

    with helpers.get_dataset_temp_mmap_path(
        fabric=fabric, data_hash=config.data.train_data_mmap_hash(), out=config.out
    ) as train_mmap_filepath, helpers.get_dataset_temp_mmap_path(
        fabric=fabric, data_hash=config.data.val_data_mmap_hash(), out=config.out
    ) as val_mmap_filepath:
        # Build datasets without a transform first. We need to know
        # `num_batches_per_epoch_per_device` before we can fully resolve transform
        # args. The transform is installed explicitly on the dataset further below.
        train_dataset: TaskDataset = helpers.get_dataset(
            fabric=fabric,
            dataset_args=config.data.get_train_args(),
            mmap_filepath=train_mmap_filepath,
        )
        val_dataset: TaskDataset = helpers.get_dataset(
            fabric=fabric,
            dataset_args=config.data.get_val_args(),
            mmap_filepath=val_mmap_filepath,
        )

        num_train_images = len(train_dataset)
        num_val_images = len(val_dataset)
        logger.info(f"Train images: {num_train_images}, Val images: {num_val_images}")
        if num_train_images == 0:
            raise RuntimeError(
                "Training dataset is empty. Please check your dataset configuration "
                "and make sure the path to the training data is correct."
            )

        train_model_args_cls = train_model_cls.get_train_model_args_cls(config.model)

        config.steps = helpers.get_steps(
            steps=config.steps, default_steps=train_model_args_cls.default_steps
        )
        batch_info = helpers.get_train_batch_info(
            batch_size=config.batch_size,
            gradient_accumulation_steps=config.gradient_accumulation_steps,
            reference_effective_global_batch_size=(
                train_model_args_cls.reference_effective_global_batch_size
            ),
            dataset=train_dataset,
            num_devices=fabric.world_size,
            loader_args=config.loader_args,
        )
        config.batch_size = batch_info.global_batch_size
        config.gradient_accumulation_steps = batch_info.gradient_accumulation_steps
        config.num_workers = common_helpers.get_num_workers(
            num_workers=config.num_workers,
            num_devices_per_node=fabric.world_size // config.num_nodes,
        )

        # TODO(Guarin, 07/25): Handle auto batch_size/num_workers.
        # Build the val dataloader without a collate function; we install the
        # fully-resolved collate on the dataloader further below. The train dataloader
        # is built further below because its arguments depend on the transforms.
        # TODO(Guarin, 07/25): Different batch_size/num_workers for validation?
        val_dataloader = helpers.get_val_dataloader(
            dataset=val_dataset,
            batch_size_per_device=batch_info.batch_size_per_device,
            num_workers=config.num_workers,
            loader_args=config.loader_args,
        )
        if batch_info.num_batches_per_epoch_per_device == 0:
            raise RuntimeError(
                "Training dataloader is empty. This can happen because training "
                "uses drop_last=True and the dataset is smaller than the "
                "per-device batch size. Reduce batch_size, use more training "
                "samples, or set loader_args.drop_last=False."
            )

        config.model_args = helpers.get_train_model_args(
            model_args=config.model_args,
            model_args_cls=train_model_args_cls,
            total_steps=no_auto(config.steps),
            gradient_accumulation_steps=batch_info.gradient_accumulation_steps,
            num_batches_per_epoch_per_device=batch_info.num_batches_per_epoch_per_device,
            model_name=config.model,
            model_init_args=model_init_args,
            data_args=config.data,
        )

        # TODO(Gabriel, 05/26): Split raw model_init_args from resolved
        # model-dependent init args. For now we patch in values that transforms need,
        # such as patch_size.
        resolved_model_init_args = dict(model_init_args)
        if hasattr(config.model_args, "patch_size"):
            patch_size = getattr(config.model_args, "patch_size")
            if patch_size not in (None, "auto"):
                resolved_model_init_args["patch_size"] = patch_size

        config.metric_args = helpers.get_metric_args(
            train_model_cls=train_model_cls,
            metric_args=config.metric_args,
            data_args=config.data,
        )
        config.torch_compile_args = helpers.get_torch_compile_args(
            train_model_cls=train_model_cls,
            torch_compile_args=config.torch_compile_args,
        )
        config.debug_args = debug_args.get_debug_args(debug_args=config.debug_args)
        # torch.compile and DebugUnderflowOverflow are mutually exclusive. Forward
        # hooks and per-tensor reductions used for debugging do not interact well
        # with compiled graphs.
        underflow_overflow.check_compile_conflict(
            debug_args=config.debug_args,
            compile_args=config.torch_compile_args,
        )

        # Resolve transform args in a single pass now that we know the
        # dataloader length and gradient accumulation steps (required for
        # step-scheduled augmentations like LTDETR).
        train_transform_args, val_transform_args = helpers.get_transform_args(
            train_model_cls=train_model_cls,
            model_name=config.model,
            transform_args=config.transform_args,
            # TODO (Lionel, 10/25): Handle ignore_index properly for object detection.
            ignore_index=getattr(config.data, "ignore_index", None),
            # Only defined for keypoint detection.
            flip_idx=getattr(config.data, "flip_idx", None),
            model_init_args=resolved_model_init_args,
            total_steps=no_auto(config.steps),
            num_batches_per_epoch_per_device=batch_info.num_batches_per_epoch_per_device,
            gradient_accumulation_steps=batch_info.gradient_accumulation_steps,
        )

        # Build transforms and collate functions from the fully-resolved args
        # and install them explicitly — no hidden mutation via shared refs.
        train_transform = helpers.get_train_transform(
            train_model_cls=train_model_cls,
            model_name=config.model,
            train_transform_args=train_transform_args,
        )
        val_transform = helpers.get_val_transform(
            train_model_cls=train_model_cls,
            model_name=config.model,
            val_transform_args=val_transform_args,
        )
        train_dataset.set_transform(train_transform)
        val_dataset.set_transform(val_transform)
        train_collate_fn = train_dataset.get_batch_collate_fn_cls()(
            split="train", transform_args=train_transform_args
        )
        val_collate_fn = val_dataset.get_batch_collate_fn_cls()(
            split="val", transform_args=val_transform_args
        )
        train_dataloader = helpers.get_train_dataloader(
            dataset=train_dataset,
            batch_size_per_device=batch_info.batch_size_per_device,
            num_workers=config.num_workers,
            loader_args=helpers.disable_persistent_workers_for_step_aware_transforms(
                config.loader_args, train_transform, train_collate_fn
            ),
        )
        train_dataloader.collate_fn = train_collate_fn  # type: ignore[assignment]
        val_dataloader.collate_fn = val_collate_fn  # type: ignore[assignment]
        # Wrap dataloaders with fabric *after* installing the collate function.
        # fabric's _FabricDataLoader snapshots the underlying dataloader; assigning
        # collate_fn on the wrapper would not reach the iterator.
        train_dataloader = fabric.setup_dataloaders(train_dataloader)  # type: ignore[assignment]
        val_dataloader = fabric.setup_dataloaders(val_dataloader)  # type: ignore[assignment]

        config.logger_args = helpers.get_logger_args(
            steps=config.steps,
            val_steps=len(val_dataloader),
            logger_args=config.logger_args,
        )
        logger_instances = helpers.get_loggers(
            logger_args=config.logger_args,
            out=out_dir,
            resume_interrupted=config.resume_interrupted,
        )
        fabric.loggers.extend(logger_instances)

        # Prepare init kwargs for train model.
        train_model_init_kwargs = {
            "model_name": config.model,
            "model_args": config.model_args,
            "data_args": config.data,
            "train_transform_args": train_transform_args,
            "val_transform_args": val_transform_args,
            "load_weights": (checkpoint is None) and (checkpoint_path is None),
            "metric_args": config.metric_args,
            "gradient_accumulation_steps": batch_info.gradient_accumulation_steps,
        }

        train_model = train_model_cls(**train_model_init_kwargs)
        # Convert before the optimizer is created and the model is compiled because this
        # replaces modules.
        train_model = helpers.convert_sync_batchnorm(model=train_model, fabric=fabric)

        # Set train mode to make sure that all parameters are in the correct state before
        # the optimizer is initialized.
        train_model.set_train_mode()
        optimizer, scheduler = train_model.get_optimizer(
            total_steps=config.steps,
            effective_global_batch_size=batch_info.effective_global_batch_size,
        )

        # Only compile model.forward since compiling the whole model will also compile
        # training_step and validation_step which are hard to compile because of metrics
        # and other non-compile-friendly code.
        # See this discussion for more information: https://github.com/Lightning-AI/pytorch-lightning/discussions/21569
        train_model.forward = _torch_compile.try_compile(
            train_model.forward,
            "model",
            torch_compile_args=config.torch_compile_args,
        )

        # NOTE(Guarin, 07/25): Fabric returns wrapped versions of the model and
        # optimizer but for all practical purposes we can treat them as the original
        # objects.
        train_model_optimizer: tuple[TrainModel, Optimizer] = fabric.setup(
            train_model, optimizer
        )
        train_model, optimizer = train_model_optimizer

        # Attach underflow/overflow debugger after Fabric setup so that forward hooks
        # are registered on the device-placed model. Disabled by default. We use the
        # monitor as a context manager so the log file is closed and hooks are
        # detached even when an exception (including the ValueError the monitor
        # itself raises on overflow) is caught inside train_task(...).
        monitor_ctx: contextlib.AbstractContextManager[UnderflowOverflowMonitor | None]
        if config.debug_args.is_underflow_overflow_enabled():
            assert config.debug_args.underflow_overflow is not None
            monitor_ctx = UnderflowOverflowMonitor(
                model=train_model,
                debug_args=config.debug_args.underflow_overflow,
                out_dir=out_dir,
                global_rank=fabric.global_rank,
            )
        else:
            monitor_ctx = contextlib.nullcontext(None)

        nancapture_ctx: contextlib.AbstractContextManager[NaNCaptureMonitor | None]
        if config.debug_args.is_nancapture_enabled():
            assert config.debug_args.nancapture is not None
            nancapture_ctx = NaNCaptureMonitor(
                train_model=train_model,
                train_model_init_kwargs=train_model_init_kwargs,
                debug_args=config.debug_args.nancapture,
                out_dir=out_dir,
                global_rank=fabric.global_rank,
                gradient_accumulation_steps=batch_info.gradient_accumulation_steps,
            )
        else:
            nancapture_ctx = contextlib.nullcontext(None)

        with monitor_ctx as underflow_overflow_monitor, nancapture_ctx as nancapture_monitor:
            logger.info(
                f"Resolved Args: {helpers.pretty_format_args(args=config.model_dump())}"
            )

            hyperparams = helpers.pretty_format_args_dict(config.model_dump())
            hyperparams.pop("resume_interrupted", None)
            hyperparams.pop("overwrite", None)
            logger_args = hyperparams.get("logger_args")
            if isinstance(logger_args, dict):
                mlflow_logger_args = logger_args.get("mlflow")
                if isinstance(mlflow_logger_args, dict):
                    mlflow_logger_args.pop("run_id", None)
            for logger_instance in fabric.loggers:
                if config.resume_interrupted:
                    hyperparams["resume_interrupted"] = True
                if config.overwrite:
                    hyperparams["overwrite"] = True
                logger_instance.log_hyperparams(hyperparams)

            # TODO(Guarin, 02/26): Add best metric to state?
            best_agg_metric_values: BestAggregatedMetricValues | None = None

            state = TrainTaskState(
                train_model=train_model,
                optimizer=optimizer,
                scheduler=scheduler,
                train_dataloader=train_dataloader,
                step=-1,
                model_class_path=train_model.get_task_model().class_path,
                model_init_args=train_model.get_task_model().init_args,
            )

            if config.resume_interrupted and checkpoint_path is not None:
                helpers.resume_from_checkpoint(
                    fabric=fabric,
                    state=state,
                    checkpoint_path=checkpoint_path,
                )
            elif checkpoint is not None:
                assert checkpoint_path is not None
                helpers.finetune_from_checkpoint(
                    state=state,
                    checkpoint=checkpoint,
                    checkpoint_path=checkpoint_path,
                )

            # Add license info and version after loading as they might be missing from
            # the checkpoint.
            state["license_info"] = LICENSE_INFO
            state["lightly_train_version"] = lightly_train.__version__

            # TODO(Guarin, 07/25): Replace with infinite batch sampler instead to avoid
            # reloading dataloader after every epoch? Is this preferred over persistent workers?
            infinite_train_dataloader = InfiniteCycleIterator(iterable=train_dataloader)

            cuda_utilization = CUDAUtilization(device=fabric.device)
            timer = TrainingStepTimer(cuda_utilization=cuda_utilization)

            helpers.log_param_and_module_info(model=train_model, optimizer=optimizer)

            start_step = state["step"] + 1
            if start_step > 0:
                logger.info(
                    f"Resuming training from step {start_step}/{config.steps}..."
                )
            else:
                logger.info(f"Training for {config.steps} steps...")
            logger.info(
                f"Gradient accumulation steps: {batch_info.gradient_accumulation_steps} "
                f"(effective global batch size: {batch_info.effective_global_batch_size})."
            )
            logger.info(
                f"Logging every {config.logger_args.log_every_num_steps} steps."
            )
            logger.info(
                f"Validating every {config.logger_args.val_every_num_steps} steps."
            )
            logger.info(
                f"Saving checkpoints every {config.save_checkpoint_args.save_every_num_steps} steps."
            )

            fabric.barrier()
            timer.reset_gpu_max_memory("train")
            timer.start()

            log_every_num_steps = no_auto(config.logger_args.log_every_num_steps)
            val_every_num_steps = no_auto(config.logger_args.val_every_num_steps)
            val_log_every_num_steps = no_auto(
                config.logger_args.val_log_every_num_steps
            )
            # Always log the first few steps and then log at a regular interval.
            log_steps = {
                step for step in [1, 2, 5, 10, 50, 100] if step < log_every_num_steps
            }
            val_log_steps = {
                step
                for step in [1, 2, 5, 10, 50, 100]
                if step < val_log_every_num_steps
            }
            for step in range(start_step, config.steps):
                state["step"] = step
                current_epoch = helpers.get_training_epoch(
                    step=step,
                    num_batches_per_epoch_per_device=batch_info.num_batches_per_epoch_per_device,
                    gradient_accumulation_steps=batch_info.gradient_accumulation_steps,
                )
                is_last_step = step + 1 == config.steps
                is_log_step = (
                    step + 1 in log_steps or (step + 1) % log_every_num_steps == 0
                )
                is_val_step = (step + 1) % val_every_num_steps == 0
                is_save_ckpt_step = (step + 1) % no_auto(
                    config.save_checkpoint_args.save_every_num_steps
                ) == 0

                timer.start_step("train_step")

                # Advance the underflow/overflow debugger to the current step so that
                # batch numbering, tracing, and abort logic are aligned with the
                # LightlyTrain training step.
                if underflow_overflow_monitor is not None:
                    underflow_overflow_monitor.set_step(step=step)

                # Reset the NaNCapture monitor's per-step buffer and snapshot RNG so
                # that, if a NaN is detected at this step, the capture includes the
                # exact microbatches and stochastic state needed for replay.
                if nancapture_monitor is not None:
                    nancapture_monitor.begin_step(step=step)

                train_transform.set_step(step)
                train_collate_fn.set_step(step)

                # We need to reinitiate the dataloader every time a step-aware transform changes its active status
                needs_reinit = (
                    train_transform.requires_dataloader_reinitialization()
                    or train_collate_fn.requires_dataloader_reinitialization()
                )
                if config.num_workers > 0 and needs_reinit:
                    infinite_train_dataloader.reset()
                    train_transform.mark_dataloader_as_reinitialized()
                    train_collate_fn.mark_dataloader_as_reinitialized()

                # Training data loading, forward passes, and gradient accumulation.
                for acc_step in range(batch_info.gradient_accumulation_steps):
                    is_accumulating = (
                        acc_step < batch_info.gradient_accumulation_steps - 1
                    )

                    timer.start_step("train_dataload")
                    batch = next(infinite_train_dataloader)
                    timer.end_step("train_dataload")

                    # Clone+detach this microbatch into the NaNCapture buffer so the
                    # captured state is decoupled from the live autograd graph.
                    if nancapture_monitor is not None:
                        nancapture_monitor.collect_batch(batch)

                    # Type ignore is needed because `train_model` is not recognized as an
                    # instance of `_FabricModule`
                    with fabric.no_backward_sync(train_model, enabled=is_accumulating):  # type: ignore[arg-type]
                        train_result = train_model.training_step(
                            fabric=fabric, batch=batch, step=step
                        )
                        fabric.backward(
                            train_result.loss / batch_info.gradient_accumulation_steps
                        )

                    # Save label grid from the first microbatch of the training step.
                    if acc_step == 0 and step < 3 and fabric.global_rank == 0:
                        helpers.save_train_step_visualizations(
                            result=train_result,
                            out_dir=out_dir,
                            step=step,
                            loggers=fabric.loggers,
                        )

                # Optimizer step and scheduler step.
                # Scan parameter gradients for NaN/Inf before the optimizer step
                # (which would corrupt the model via the bad gradient). On detection,
                # the monitor saves the capture and raises NaNDetectedError, halting
                # training.
                if nancapture_monitor is not None:
                    nancapture_monitor.check_and_capture(train_model)
                # clip_gradients returns the total gradient norm before clipping. It is
                # None for models that do not support gradient norm logging.
                gradient_norm = train_model.clip_gradients(
                    fabric=fabric, optimizer=optimizer
                )
                optimizer.step()
                optimizer.zero_grad()
                scheduler.step()

                # Call the on_train_batch_end hook.
                train_model.on_train_batch_end()

                timer.end_step("train_step")
                timer.record_gpu_stats("train")

                if is_log_step or is_last_step:
                    train_log_dict = train_result.log_dict
                    train_agg_metric_values = (
                        train_result.metrics.compute_aggregated_values()
                    )
                    train_result.metrics.reset()
                    timer_agg = timer.get_aggregated_metrics(fabric)

                    current_lr = helpers.get_current_learning_rate(
                        optimizer=optimizer, scheduler=scheduler
                    )
                    train_log_dict["learning_rate"] = current_lr
                    grad_norm_value = (
                        float(gradient_norm.detach())
                        if gradient_norm is not None
                        else None
                    )
                    if grad_norm_value is not None:
                        train_log_dict["gradient_norm"] = grad_norm_value

                    helpers.log_step(
                        split="train",
                        step=step,
                        max_steps=config.steps,
                        epoch=current_epoch,
                        agg_metric_values=train_agg_metric_values,
                        task=config.task,
                        timer_agg=timer_agg,
                        num_samples_per_step_global=batch_info.effective_global_batch_size,
                        learning_rate=current_lr,
                        gradient_norm=grad_norm_value,
                    )
                    helpers.add_timer_logs(
                        timer_agg=timer_agg,
                        log_dict=train_log_dict,
                        split="train",
                        num_samples_per_step_global=batch_info.effective_global_batch_size,
                    )
                    helpers.log_fabric(
                        fabric=fabric,
                        log_dict=train_log_dict,
                        agg_metric_values=train_agg_metric_values,
                        step=step,
                        epoch=current_epoch,
                    )

                if config.save_checkpoint_args.save_last and (
                    is_save_ckpt_step or is_last_step
                ):
                    # Checkpoint saving and export.
                    helpers.save_checkpoint(
                        fabric=fabric, out_dir=out_dir, state=state, best_or_last="last"
                    )

                    model_dict = {
                        "model_class_path": state["model_class_path"],
                        "model_init_args": state["model_init_args"],
                        "train_model": train_model.get_export_state_dict(),
                        "license_info": state.get("license_info", ""),
                    }

                    helpers.export_model(
                        out_dir=out_dir, model_dict=model_dict, best_or_last="last"
                    )

                if is_val_step or is_last_step:
                    fabric.barrier()
                    logger.info("Validating...")
                    train_model.eval()

                    val_agg_metric_values: AggregatedMetricValues | None = None

                    # Reset GPU memory tracking before val phase.
                    timer.reset_gpu_max_memory("val")

                    val_dataloader_iter = iter(val_dataloader)
                    # TODO (Lionel, 02/26): Average metrics during validation instead of
                    # only singular metrics at the end of the epoch.
                    for val_step in range(len(val_dataloader)):
                        is_last_val_step = val_step + 1 == len(val_dataloader)
                        is_val_log_step = (
                            val_step + 1 in val_log_steps
                            or (val_step + 1) % val_log_every_num_steps == 0
                        )

                        timer.start_step("val_step")
                        timer.start_step("val_dataload")
                        val_batch = next(val_dataloader_iter)
                        timer.end_step("val_dataload")

                        # Validation forward pass.
                        with torch.no_grad():
                            val_result = train_model.validation_step(
                                fabric=fabric,
                                batch=val_batch,
                                step=val_step,
                            )

                        if val_step < 3 and fabric.global_rank == 0:
                            helpers.save_val_step_visualizations(
                                result=val_result,
                                out_dir=out_dir,
                                val_step=val_step,
                                global_step=step,
                                loggers=fabric.loggers,
                            )

                        timer.end_step("val_step")
                        timer.record_gpu_stats("val")

                        if is_last_val_step:
                            val_agg_metric_values = (
                                val_result.metrics.compute_aggregated_values()
                            )
                            val_result.metrics.reset()
                            best_agg_metric_values = helpers.get_best_metrics(
                                best_agg_metric_values=best_agg_metric_values,
                                last_agg_metric_values=val_agg_metric_values,
                                step=step,
                                metric_args=config.metric_args,
                            )

                            timer_agg = timer.get_aggregated_metrics(fabric)

                            helpers.log_step(
                                split="val",
                                step=val_step,
                                max_steps=len(val_dataloader),
                                epoch=current_epoch,
                                agg_metric_values=val_agg_metric_values,
                                task=config.task,
                                timer_agg=timer_agg,
                                num_samples_per_step_global=batch_info.global_batch_size,
                            )
                            helpers.add_timer_logs(
                                timer_agg=timer_agg,
                                log_dict=val_result.log_dict,
                                split="val",
                                num_samples_per_step_global=batch_info.global_batch_size,
                            )
                            helpers.log_fabric(
                                fabric=fabric,
                                log_dict=val_result.log_dict,
                                agg_metric_values=val_agg_metric_values,
                                step=step,
                                epoch=current_epoch,
                            )

                            if (
                                config.save_checkpoint_args.save_best
                                and best_agg_metric_values.step == step
                            ):
                                helpers.save_checkpoint(
                                    fabric=fabric,
                                    out_dir=out_dir,
                                    state=state,
                                    best_or_last="best",
                                )
                                model_dict = {
                                    "model_class_path": state["model_class_path"],
                                    "model_init_args": state["model_init_args"],
                                    "train_model": train_model.get_export_state_dict(),
                                    "license_info": state.get("license_info", ""),
                                }
                                helpers.export_model(
                                    out_dir=out_dir,
                                    model_dict=model_dict,
                                    best_or_last="best",
                                )

                            # Log training summary after validation.
                            timer_agg = timer.get_aggregated_metrics(fabric)
                            helpers.log_training_summary(
                                timer_agg=timer_agg,
                                fabric=fabric,
                                last_val_agg_metric_values=val_agg_metric_values,
                                best_val_agg_metric_values=best_agg_metric_values,
                                step=step,
                                global_batch_size=batch_info.global_batch_size,
                                gradient_accumulation_steps=batch_info.gradient_accumulation_steps,
                            )

                        elif is_val_log_step:
                            # Show that we are making progress. Metrics are only calculated
                            # at the end of the validation loop.
                            timer_agg = timer.get_aggregated_metrics(fabric)
                            helpers.log_step(
                                split="val",
                                step=val_step,
                                max_steps=len(val_dataloader),
                                epoch=current_epoch,
                                agg_metric_values=None,
                                task=config.task,
                                timer_agg=timer_agg,
                                num_samples_per_step_global=batch_info.global_batch_size,
                            )
                    train_model.set_train_mode()
                    fabric.barrier()
        timer.stop()
        logger.info("Training completed.")


class TrainTaskConfig(PydanticConfig):
    out: PathLike
    data: TaskDataArgs
    model: str
    task: Literal[
        "image_classification",
        "image_classification_multihead",
        "instance_segmentation",
        "keypoint_detection",
        "oriented_object_detection",
        "panoptic_segmentation",
        "semantic_segmentation",
        "semantic_segmentation_multihead",
        "object_detection",
    ]
    steps: int | Literal["auto"] = "auto"
    batch_size: int | Literal["auto"] = "auto"
    num_workers: int | Literal["auto"] = "auto"
    devices: int | str | list[int] = "auto"
    num_nodes: int = 1
    resume_interrupted: bool = False
    checkpoint: PathLike | None = None
    reuse_class_head: bool = False
    overwrite: bool = False
    accelerator: str | Accelerator = "auto"
    strategy: str | Strategy = "auto"
    precision: _PRECISION_INPUT | Literal["auto"] = "auto"
    float32_matmul_precision: Literal["auto", "highest", "high", "medium"] = "auto"
    seed: int = 0
    logger_args: dict[str, Any] | TaskLoggerArgs | None = None
    model_args: dict[str, Any] | TrainModelArgs | None = None
    transform_args: dict[str, Any] | None = None
    metric_args: dict[str, Any] | TaskMetricArgs | None = None
    loader_args: dict[str, Any] | None = None
    save_checkpoint_args: dict[str, Any] | TaskSaveCheckpointArgs | None = None
    torch_compile_args: dict[str, Any] | TorchCompileArgs | None = None
    gradient_accumulation_steps: int | Literal["auto"] = "auto"
    debug_args: dict[str, Any] | DebugArgs | None = None

    # Allow arbitrary field types such as Module, Dataset, Accelerator, ...
    model_config = ConfigDict(arbitrary_types_allowed=True)

    @field_validator("data", mode="before")
    @classmethod
    def _load_yaml_if_path(cls, v: Any) -> Any:
        return data_helpers.load_data_yaml_if_path(
            v, cls.model_fields["data"].annotation
        )


class ImageClassificationMulticlassTrainTaskConfig(TrainTaskConfig):
    data: ImageClassificationMulticlassDataArgs
    task: Literal["image_classification"] = "image_classification"


class ImageClassificationMultilabelTrainTaskConfig(TrainTaskConfig):
    data: ImageClassificationMultilabelDataArgs
    task: Literal["image_classification"] = "image_classification"


class InstanceSegmentationTrainTaskConfig(TrainTaskConfig):
    data: Annotated[
        Union[YOLOInstanceSegmentationDataArgs, COCOInstanceSegmentationDataArgs],
        Field(discriminator="format"),
    ]
    task: Literal["instance_segmentation"] = "instance_segmentation"

    @override
    @field_validator("data", mode="before")
    @classmethod
    def _load_yaml_if_path(cls, v: Any) -> Any:
        data_dict = data_helpers.load_data_yaml_if_path(
            v, cls.model_fields["data"].annotation
        )
        return data_helpers.set_default_data_format(data_dict, default="yolo")


class KeypointDetectionTrainTaskConfig(TrainTaskConfig):
    data: Annotated[
        Union[YOLOKeypointDetectionDataArgs, COCOKeypointDetectionDataArgs],
        Field(discriminator="format"),
    ]
    task: Literal["keypoint_detection"] = "keypoint_detection"

    @override
    @field_validator("data", mode="before")
    @classmethod
    def _load_yaml_if_path(cls, v: Any) -> Any:
        data_dict = data_helpers.load_data_yaml_if_path(
            v, cls.model_fields["data"].annotation
        )
        return data_helpers.set_default_data_format(data_dict, default="yolo")


class OrientedObjectDetectionTrainTaskConfig(TrainTaskConfig):
    data: YOLOOrientedObjectDetectionDataArgs
    task: Literal["oriented_object_detection"] = "oriented_object_detection"


class PanopticSegmentationTrainTaskConfig(TrainTaskConfig):
    data: MaskPanopticSegmentationDataArgs
    task: Literal["panoptic_segmentation"] = "panoptic_segmentation"


class ObjectDetectionTrainTaskConfig(TrainTaskConfig):
    data: Annotated[
        Union[YOLOObjectDetectionDataArgs, COCOObjectDetectionDataArgs],
        Field(discriminator="format"),
    ]
    task: Literal["object_detection"] = "object_detection"

    @override
    @field_validator("data", mode="before")
    @classmethod
    def _load_yaml_if_path(cls, v: Any) -> Any:
        data_dict = data_helpers.load_data_yaml_if_path(
            v, cls.model_fields["data"].annotation
        )
        return data_helpers.set_default_data_format(data_dict, default="yolo")


class SemanticSegmentationTrainTaskConfig(TrainTaskConfig):
    data: MaskSemanticSegmentationDataArgs
    task: Literal["semantic_segmentation"] = "semantic_segmentation"


class SemanticSegmentationMultiheadTrainTaskConfig(TrainTaskConfig):
    data: MaskSemanticSegmentationDataArgs
    task: Literal["semantic_segmentation_multihead"] = "semantic_segmentation_multihead"


class ImageClassificationMultiheadMulticlassTrainTaskConfig(TrainTaskConfig):
    data: ImageClassificationMulticlassDataArgs
    task: Literal["image_classification_multihead"] = "image_classification_multihead"


class ImageClassificationMultiheadMultilabelTrainTaskConfig(TrainTaskConfig):
    data: ImageClassificationMultilabelDataArgs
    task: Literal["image_classification_multihead"] = "image_classification_multihead"
