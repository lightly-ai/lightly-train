#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

import copy
import logging
import math
from typing import Any, ClassVar, Literal

import torch
from lightning_fabric import Fabric
from pydantic import AliasChoices, Field
from torch import Tensor
from torch.nn.modules.module import _IncompatibleKeys
from torch.optim import AdamW, Optimizer  # type: ignore[attr-defined]
from torch.optim.lr_scheduler import LRScheduler

from lightly_train._configs.validate import no_auto
from lightly_train._data.yolo_oriented_object_detection_dataset import (
    YOLOOrientedObjectDetectionDataArgs,
)
from lightly_train._distributed import reduce_dict
from lightly_train._metrics.oriented_object_detection.task_metric import (
    OrientedObjectDetectionTaskMetric,
    OrientedObjectDetectionTaskMetricArgs,
)
from lightly_train._optim import optimizer_helpers
from lightly_train._pre_post_processing.oriented_object_detection import (
    OrientedObjectDetectionBatchOutput,
    OrientedObjectDetectionPrediction,
    decode_oriented_object_detection_output,
)
from lightly_train._task_models.ema import ModelEMA
from lightly_train._task_models.ltdetr_components.flat_cosine import (
    FlatCosineLRScheduler,
)
from lightly_train._task_models.ltdetr_components.ltdetr_schedule import (
    resolve_ltdetr_step_schedule,
)
from lightly_train._task_models.ltdetr_oriented_object_detection.task_model import (
    LTDETROrientedObjectDetection,
)
from lightly_train._task_models.ltdetr_oriented_object_detection.transforms import (
    LTDETROrientedObjectDetectionTrainTransform,
    LTDETROrientedObjectDetectionTrainTransformArgs,
    LTDETROrientedObjectDetectionValTransform,
    LTDETROrientedObjectDetectionValTransformArgs,
)
from lightly_train._task_models.oriented_object_detection_components.criterion import (
    OrientedObjectDetectionCriterion,
)
from lightly_train._task_models.oriented_object_detection_components.denoising import (
    get_oriented_denoising_queries,
)
from lightly_train._task_models.oriented_object_detection_components.matcher import (
    OrientedHungarianMatcher,
)
from lightly_train._task_models.oriented_object_detection_components.targets import (
    get_oriented_targets,
)
from lightly_train._task_models.task_model import TaskModel
from lightly_train._task_models.train_model import (
    TaskStepResult,
    TrainModel,
    TrainModelArgs,
)
from lightly_train._torch_compile import TorchCompileArgs
from lightly_train._torch_helpers import total_gradient_norm
from lightly_train._visualize import oriented_object_detection
from lightly_train.types import OrientedObjectDetectionBatch, PathLike

logger = logging.getLogger(__name__)

_LOSS_NAMES = ["loss", "loss_focal", "loss_l1", "loss_kld"]


class LTDETROrientedObjectDetectionTrainArgs(TrainModelArgs):
    """Training args for LTDETR oriented object detection.

    The defaults follow the X model of RiO-DETR on DOTA-v1.0.
    """

    reference_effective_global_batch_size: ClassVar[int] = 16
    # 72 epochs on the 21046 tiles of the DOTA-v1.0 trainval split.
    default_steps: ClassVar[int] = 94_680

    patch_size: int | Literal["auto"] = "auto"

    backbone_weights: PathLike | None = None
    backbone_args: dict[str, Any] = {}
    backbone_freeze: bool = False

    # EMA configuration.
    use_ema_model: bool = True
    ema_momentum: float = 0.9999
    ema_warmup_steps: int = 2000

    # Matcher.
    matcher_weight_dict: dict[str, float] = Field(
        default_factory=lambda: {
            "cost_class": 2.0,
            "cost_hausdorff": 5.0,
            "cost_kld": 5.0,
        }
    )
    matcher_alpha: float = 0.25
    matcher_gamma: float = 2.0

    # Criterion.
    loss_weight_dict: dict[str, float] = Field(
        default_factory=lambda: {"loss_focal": 1.0, "loss_l1": 5.0, "loss_kld": 5.0}
    )
    loss_alpha: float = 0.75
    loss_gamma: float = 2.0

    # Miscellaneous.
    gradient_clip_val: float = 0.1

    # Optimizer configuration.
    lr: float = Field(
        default=8e-5,
        validation_alias=AliasChoices("lr", "optimizer_lr"),
    )
    backbone_lr_factor: float = 0.1
    weight_decay: float = Field(
        default=1.25e-4,
        validation_alias=AliasChoices("weight_decay", "optimizer_weight_decay"),
    )
    optimizer_betas: tuple[float, float] = (0.9, 0.999)

    # Scheduler configuration.
    lr_warmup_steps: int | Literal["auto"] = Field(
        default="auto",
        validation_alias=AliasChoices("lr_warmup_steps", "scheduler_warmup_steps"),
    )
    scheduler_flat_steps: int | Literal["auto"] = "auto"
    scheduler_no_aug_steps: int | Literal["auto"] = "auto"

    def resolve_auto(
        self,
        total_steps: int,
        gradient_accumulation_steps: int,
        num_batches_per_epoch_per_device: int,
        model_name: str,
        model_init_args: dict[str, Any],
        data_args: Any,
    ) -> None:
        if self.patch_size == "auto":
            self.patch_size = int(model_init_args.get("patch_size") or 16)
        schedule = resolve_ltdetr_step_schedule(
            total_steps=total_steps,
            num_batches_per_epoch_per_device=num_batches_per_epoch_per_device,
            gradient_accumulation_steps=gradient_accumulation_steps,
        )
        if self.lr_warmup_steps == "auto":
            self.lr_warmup_steps = schedule.step_start
        if self.scheduler_flat_steps == "auto":
            self.scheduler_flat_steps = schedule.step_flat
        if self.scheduler_no_aug_steps == "auto":
            self.scheduler_no_aug_steps = total_steps - schedule.step_stop


class LTDETROrientedObjectDetectionTrain(TrainModel):
    task = "oriented_object_detection"
    train_model_args_cls = LTDETROrientedObjectDetectionTrainArgs
    task_metric_args_cls = OrientedObjectDetectionTaskMetricArgs
    task_model_cls = LTDETROrientedObjectDetection
    train_transform_cls = LTDETROrientedObjectDetectionTrainTransform
    val_transform_cls = LTDETROrientedObjectDetectionValTransform
    torch_compile_args_cls = TorchCompileArgs

    def __init__(
        self,
        *,
        model_name: str,
        model_args: LTDETROrientedObjectDetectionTrainArgs,
        data_args: YOLOOrientedObjectDetectionDataArgs,
        train_transform_args: LTDETROrientedObjectDetectionTrainTransformArgs,
        val_transform_args: LTDETROrientedObjectDetectionValTransformArgs,
        load_weights: bool,
        metric_args: OrientedObjectDetectionTaskMetricArgs,
        gradient_accumulation_steps: int,
    ) -> None:
        super().__init__()

        self.model_args = model_args
        normalize = no_auto(val_transform_args.normalize)
        self.model: LTDETROrientedObjectDetection = LTDETROrientedObjectDetection(
            model_name=model_name,
            image_size=no_auto(val_transform_args.image_size),
            classes=data_args.included_classes,
            image_normalize=None if normalize is None else normalize.model_dump(),
            backbone_freeze=model_args.backbone_freeze,
            backbone_args=model_args.backbone_args or None,
            patch_size=no_auto(model_args.patch_size),
            backbone_weights=model_args.backbone_weights,
            load_weights=load_weights,
        )

        self.ema_model_state_dict_key_prefix = "ema_model."
        self.ema_model: ModelEMA | None = None
        if model_args.use_ema_model:
            self.ema_model = ModelEMA(
                model=self.model,
                decay=model_args.ema_momentum,
                warmups=model_args.ema_warmup_steps,
            )

        self.criterion = OrientedObjectDetectionCriterion(
            matcher=OrientedHungarianMatcher(
                alpha=model_args.matcher_alpha,
                gamma=model_args.matcher_gamma,
                **model_args.matcher_weight_dict,
            ),
            weight_dict=model_args.loss_weight_dict,
            alpha=model_args.loss_alpha,
            gamma=model_args.loss_gamma,
        )

        class_names = list(data_args.included_classes.values())
        self.metric_args = metric_args
        self.train_metrics = OrientedObjectDetectionTaskMetric(
            task_metric_args=metric_args,
            split="train",
            class_names=class_names,
            loss_names=_LOSS_NAMES,
            train_loss_running_mean_window=gradient_accumulation_steps,
        )
        self.val_metrics = OrientedObjectDetectionTaskMetric(
            task_metric_args=metric_args,
            split="val",
            class_names=class_names,
            loss_names=_LOSS_NAMES,
        )

        self.viz_score_threshold = 0.3
        self.viz_max_images = 4

    def load_train_state_dict(
        self, state_dict: dict[str, Any], strict: bool = True, assign: bool = False
    ) -> Any:
        """Loads the model state dict.

        Overloads the default implementation to use the task model's loading logic.
        This allows loading weights from an EMA model into the training model.
        """
        missing_keys, unexpected_keys = self.model.load_train_state_dict(
            state_dict,
            strict=strict,
            assign=assign,
        )
        if self.ema_model is not None:
            missing_keys_ema, unexpected_keys_ema = (
                self.ema_model.model.load_train_state_dict(  # type: ignore
                    # Copy to avoid assigning the same weights to both models
                    copy.deepcopy(state_dict),
                    strict=strict,
                    assign=assign,
                )
            )
            missing_keys.extend(missing_keys_ema)
            unexpected_keys.extend(unexpected_keys_ema)
        return _IncompatibleKeys(missing_keys, unexpected_keys)

    def get_export_state_dict(self) -> dict[str, Any]:
        """Returns the state dict for exporting."""
        state_dict = super().get_export_state_dict()
        if self.ema_model is not None:
            # Only keep EMA weights for export
            state_dict = {
                k: v
                for k, v in state_dict.items()
                if k.startswith(self.ema_model_state_dict_key_prefix)
            }
        return state_dict

    def set_train_mode(self) -> None:
        super().set_train_mode()
        self.criterion.train()
        if self.model_args.backbone_freeze:
            self.model.freeze_backbone()

    def training_step(
        self, fabric: Fabric, batch: OrientedObjectDetectionBatch, step: int
    ) -> TaskStepResult:
        images = batch["image"]
        targets = get_oriented_targets(batch)
        height, width = images.shape[-2:]
        decoder = self.model.decoder
        denoising = get_oriented_denoising_queries(
            targets,
            num_classes=decoder.num_classes,
            num_queries=decoder.num_queries,
            num_denoising=decoder.num_denoising,
            label_noise_ratio=decoder.label_noise_ratio,
            box_noise_scale=decoder.box_noise_scale,
            image_size=(height, width),
        )
        outputs = self.model._forward_train(images, denoising=denoising)
        loss_dict = self.criterion(
            outputs,
            targets,
            denoising=denoising,
            image_size=(height, width),
            world_size=fabric.world_size,
        )
        total_loss = self._update_losses(
            self.train_metrics, loss_dict=loss_dict, batch_size=len(images)
        )
        if self.metric_args.train:
            _update_predictions(
                self.train_metrics,
                predictions=self._decode_outputs(outputs, batch=batch),
                batch=batch,
            )
        return TaskStepResult(
            loss=total_loss,
            log_dict={},
            metrics=self.train_metrics,
            visualization=self._get_visualization(batch),
        )

    def on_train_batch_end(self) -> None:
        if self.ema_model is not None:
            self.ema_model.update(self.model)

    def validation_step(
        self, fabric: Fabric, batch: OrientedObjectDetectionBatch, step: int
    ) -> TaskStepResult:
        images = batch["image"]
        height, width = images.shape[-2:]
        model = self.model if self.ema_model is None else self.ema_model.model
        with torch.no_grad():
            outputs = model._forward_train(images)  # type: ignore[operator]
            loss_dict = self.criterion(
                outputs,
                get_oriented_targets(batch),
                denoising=None,
                image_size=(height, width),
                world_size=fabric.world_size,
            )
        total_loss = self._update_losses(
            self.val_metrics, loss_dict=loss_dict, batch_size=len(images)
        )
        predictions = self._decode_outputs(outputs, batch=batch)
        _update_predictions(self.val_metrics, predictions=predictions, batch=batch)
        return TaskStepResult(
            loss=total_loss,
            log_dict={},
            metrics=self.val_metrics,
            visualization=self._get_visualization(batch, predictions=predictions),
        )

    def _update_losses(
        self,
        metrics: OrientedObjectDetectionTaskMetric,
        loss_dict: dict[str, Tensor],
        batch_size: int,
    ) -> Tensor:
        """Logs the losses of the last layer and returns the sum of all losses."""
        total_loss = torch.stack(list(loss_dict.values())).sum()
        # Average losses across devices.
        log_dict = reduce_dict(loss_dict)
        metrics.update_with_losses(
            {
                "loss": total_loss.detach(),
                **{name: log_dict[name].detach() for name in _LOSS_NAMES[1:]},
            },
            weight=batch_size,
        )
        return total_loss

    def _decode_outputs(
        self, outputs: dict[str, Any], batch: OrientedObjectDetectionBatch
    ) -> list[OrientedObjectDetectionPrediction]:
        """Returns predictions in pixels of the batch images with internal class ids."""
        logits = outputs["pred_logits"].detach()
        height, width = batch["image"].shape[-2:]
        return decode_oriented_object_detection_output(
            raw=OrientedObjectDetectionBatchOutput(
                logits=logits, boxes=outputs["pred_boxes"].detach()
            ),
            image_size=(height, width),
            target_sizes=[(width, height)] * len(logits),
            num_top_queries=self.model.num_top_queries,
        )

    def _get_visualization(
        self,
        batch: OrientedObjectDetectionBatch,
        predictions: list[OrientedObjectDetectionPrediction] | None = None,
    ) -> oriented_object_detection.OrientedObjectDetectionTaskStepVisualization:
        return oriented_object_detection.OrientedObjectDetectionTaskStepVisualization(
            batch=batch,
            # Plain dicts: with DDP, Fabric rebuilds mappings as `type(x)(dict)` if
            # lightning-utilities<0.15.
            predictions=None
            if predictions is None
            else [dict(prediction) for prediction in predictions],
            class_names=self.model.included_classes,
            image_normalize=self.model.image_normalize,
            max_images=self.viz_max_images,
            score_threshold=self.viz_score_threshold,
        )

    def get_optimizer(
        self,
        total_steps: int,
        effective_global_batch_size: int,
    ) -> tuple[Optimizer, LRScheduler]:
        _, params_no_wd_list = optimizer_helpers.get_weight_decay_parameters(
            modules=[self.model]
        )
        params_no_wd = set(params_no_wd_list)

        param_groups = []
        lr = self.model_args.lr * math.sqrt(
            effective_global_batch_size
            / self.model_args.reference_effective_global_batch_size
        )
        backbone_lr = lr * self.model_args.backbone_lr_factor

        # The other parameters of the wrapper are randomly initialized. They are trained
        # with the learning rate of the detector.
        backbone_params = list(self.model.backbone.backbone_model.parameters())
        backbone_param_ids = {id(p) for p in backbone_params}
        connector_params = [
            p
            for p in self.model.backbone.parameters()
            if id(p) not in backbone_param_ids
        ]

        backbone_params_wd = [p for p in backbone_params if p not in params_no_wd]
        backbone_params_no_wd = [p for p in backbone_params if p in params_no_wd]
        if backbone_params_wd:
            param_groups.append(
                {
                    "name": "backbone",
                    "params": backbone_params_wd,
                    "lr": backbone_lr,
                }
            )
        if backbone_params_no_wd:
            param_groups.append(
                {
                    "name": "backbone_no_wd",
                    "params": backbone_params_no_wd,
                    "lr": backbone_lr,
                    "weight_decay": 0.0,
                }
            )

        detector_params = (
            connector_params
            + list(self.model.encoder.parameters())
            + list(self.model.decoder.parameters())
        )
        detector_params_wd = [p for p in detector_params if p not in params_no_wd]
        detector_params_no_wd = [p for p in detector_params if p in params_no_wd]
        if detector_params_wd:
            param_groups.append(
                {
                    "name": "detector",
                    "params": detector_params_wd,
                }
            )
        if detector_params_no_wd:
            param_groups.append(
                {
                    "name": "detector_no_wd",
                    "params": detector_params_no_wd,
                    "weight_decay": 0.0,
                }
            )

        optim = AdamW(
            param_groups,
            lr=lr,
            betas=self.model_args.optimizer_betas,
            weight_decay=self.model_args.weight_decay,
        )
        return optim, FlatCosineLRScheduler(
            optimizer=optim,
            total_steps=total_steps,
            warmup_steps=no_auto(self.model_args.lr_warmup_steps),
            flat_steps=no_auto(self.model_args.scheduler_flat_steps),
            no_aug_steps=no_auto(self.model_args.scheduler_no_aug_steps),
        )

    def get_task_model(self) -> TaskModel:
        return self.model

    def clip_gradients(self, fabric: Fabric, optimizer: Optimizer) -> Tensor | None:
        gradient_clip_val = self.model_args.gradient_clip_val
        if gradient_clip_val > 0:
            return fabric.clip_gradients(
                module=self,
                optimizer=optimizer,
                max_norm=gradient_clip_val,
                error_if_nonfinite=False,
            )
        # Clipping disabled: return the total norm for logging without mutating grads.
        return total_gradient_norm(self.parameters())


def _update_predictions(
    metrics: OrientedObjectDetectionTaskMetric,
    predictions: list[OrientedObjectDetectionPrediction],
    batch: OrientedObjectDetectionBatch,
) -> None:
    """Updates the metrics in pixels of the batch images."""
    metrics.update_with_predictions(
        preds=[
            {
                "labels": prediction.labels,
                "scores": prediction.scores,
                "boxes": prediction.bboxes,
            }
            for prediction in predictions
        ],
        target=[
            {"labels": labels, "boxes": boxes}
            for labels, boxes in zip(batch["classes"], batch["bboxes"])
        ],
    )
