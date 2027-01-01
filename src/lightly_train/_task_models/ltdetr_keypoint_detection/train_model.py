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
from torch.optim.lr_scheduler import (  # type: ignore[attr-defined]
    LinearLR,
    LRScheduler,
)
from typing_extensions import override

from lightly_train._configs.validate import no_auto
from lightly_train._data.keypoint_detection_dataset import (
    COCOKeypointDetectionDataArgs,
    YOLOKeypointDetectionDataArgs,
)
from lightly_train._distributed import reduce_dict
from lightly_train._metrics.keypoint_detection.task_metric import (
    KeypointDetectionTaskMetric,
    KeypointDetectionTaskMetricArgs,
)
from lightly_train._optim import optimizer_helpers
from lightly_train._pre_post_processing.keypoint_detection import (
    KeypointDetectionBatchOutput,
    KeypointDetectionPrediction,
    decode_keypoint_detection_output,
)
from lightly_train._task_models.ema import ModelEMA
from lightly_train._task_models.keypoint_detection_components.criterion import (
    KeypointDetectionCriterion,
)
from lightly_train._task_models.keypoint_detection_components.denoising import (
    get_keypoint_denoising_queries,
)
from lightly_train._task_models.keypoint_detection_components.matcher import (
    KeypointHungarianMatcher,
)
from lightly_train._task_models.keypoint_detection_components.targets import (
    get_keypoint_targets,
)
from lightly_train._task_models.ltdetr_keypoint_detection.config import (
    LTDETR_POSE_MODEL_REGISTRY,
)
from lightly_train._task_models.ltdetr_keypoint_detection.task_model import (
    LTDETRKeypointDetection,
)
from lightly_train._task_models.ltdetr_keypoint_detection.transforms import (
    LTDETRKeypointDetectionTrainTransform,
    LTDETRKeypointDetectionTrainTransformArgs,
    LTDETRKeypointDetectionValTransform,
    LTDETRKeypointDetectionValTransformArgs,
)
from lightly_train._task_models.task_model import TaskModel
from lightly_train._task_models.train_model import (
    TaskStepResult,
    TrainModel,
    TrainModelArgs,
)
from lightly_train._torch_compile import TorchCompileArgs
from lightly_train._torch_helpers import total_gradient_norm
from lightly_train._visualize import keypoint_detection
from lightly_train.types import KeypointDetectionBatch, PathLike

logger = logging.getLogger(__name__)

_LOSS_NAMES = ["loss", "loss_vfl", "loss_keypoints", "loss_oks"]


class LTDETRKeypointDetectionTrainArgs(TrainModelArgs):
    """Training args for LTDETR (EdgeCrafter/ECViT) keypoint detection."""

    reference_effective_global_batch_size: ClassVar[int] = 32
    # ECPose S/M schedule: 92 epochs on the COCO images with labeled keypoints.
    default_steps: ClassVar[int] = 162_656

    # ECViT (EdgeCrafter) backbones all use a fixed patch size of 16.
    patch_size: int | Literal["auto"] | None = "auto"

    # The task model rejects other backbone_args and backbone_weights for ECViT.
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
            "cost_keypoints": 10.0,
            "cost_oks": 4.0,
        }
    )
    matcher_alpha: float = 0.25
    matcher_gamma: float = 2.0

    # Criterion.
    loss_weight_dict: dict[str, float] = Field(
        default_factory=lambda: {
            "loss_vfl": 2.0,
            "loss_keypoints": 10.0,
            "loss_oks": 4.0,
        }
    )
    loss_alpha: float = 0.25
    loss_gamma: float = 2.0

    # Miscellaneous.
    gradient_clip_val: float = 0.1

    # Optimizer configuration.
    lr: float = Field(
        default=5e-4,
        validation_alias=AliasChoices("lr", "optimizer_lr"),
    )
    backbone_lr_factor: float = 0.05
    weight_decay: float = Field(
        default=1e-4,
        validation_alias=AliasChoices("weight_decay", "optimizer_weight_decay"),
    )
    optimizer_betas: tuple[float, float] = (0.9, 0.999)

    # The learning rate stays constant after the warmup.
    scheduler_start_factor: float = 0.01
    lr_warmup_steps: int | Literal["auto"] = Field(
        default="auto",
        validation_alias=AliasChoices("lr_warmup_steps", "scheduler_warmup_steps"),
    )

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
            patch_size = model_init_args.get("patch_size", None)
            self.patch_size = int(patch_size) if patch_size is not None else 16
        if self.lr_warmup_steps == "auto":
            # Shorter warmup for runs with less than 5000 steps.
            self.lr_warmup_steps = max(1, min(500, total_steps // 10))


class LTDETRKeypointDetectionLargeTrainArgs(LTDETRKeypointDetectionTrainArgs):
    # ECPose L/X schedule: 74 epochs on the COCO images with labeled keypoints.
    default_steps: ClassVar[int] = 130_832

    backbone_lr_factor: float = 0.005
    weight_decay: float = Field(
        default=1.25e-4,
        validation_alias=AliasChoices("weight_decay", "optimizer_weight_decay"),
    )


_LARGE_BACKBONES = {
    "edgecrafter/ecvits",
    "edgecrafter/ecvitsplus",
}


class LTDETRKeypointDetectionTrain(TrainModel):
    task = "keypoint_detection"
    train_model_args_cls = LTDETRKeypointDetectionTrainArgs
    task_metric_args_cls = KeypointDetectionTaskMetricArgs
    task_model_cls = LTDETRKeypointDetection
    train_transform_cls = LTDETRKeypointDetectionTrainTransform
    val_transform_cls = LTDETRKeypointDetectionValTransform
    torch_compile_args_cls = TorchCompileArgs

    @override
    @classmethod
    def get_train_model_args_cls(
        cls, model_name: str
    ) -> type[LTDETRKeypointDetectionTrainArgs]:
        config = LTDETR_POSE_MODEL_REGISTRY.get(alias=model_name)()
        if config.backbone_name in _LARGE_BACKBONES:
            return LTDETRKeypointDetectionLargeTrainArgs
        return LTDETRKeypointDetectionTrainArgs

    def __init__(
        self,
        *,
        model_name: str,
        model_args: LTDETRKeypointDetectionTrainArgs,
        data_args: YOLOKeypointDetectionDataArgs | COCOKeypointDetectionDataArgs,
        train_transform_args: LTDETRKeypointDetectionTrainTransformArgs,
        val_transform_args: LTDETRKeypointDetectionValTransformArgs,
        load_weights: bool,
        metric_args: KeypointDetectionTaskMetricArgs,
        gradient_accumulation_steps: int,
    ) -> None:
        super().__init__()

        self.model_args = model_args
        normalize = no_auto(val_transform_args.normalize)
        self.model: LTDETRKeypointDetection = LTDETRKeypointDetection(
            model_name=model_name,
            image_size=no_auto(val_transform_args.image_size),
            classes=data_args.included_classes,
            num_keypoints=data_args.num_keypoints,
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

        oks_sigmas = data_args.oks_sigmas
        self.criterion = KeypointDetectionCriterion(
            matcher=KeypointHungarianMatcher(
                sigmas=oks_sigmas,
                alpha=model_args.matcher_alpha,
                gamma=model_args.matcher_gamma,
                **model_args.matcher_weight_dict,
            ),
            sigmas=oks_sigmas,
            weight_dict=model_args.loss_weight_dict,
            alpha=model_args.loss_alpha,
            gamma=model_args.loss_gamma,
        )

        class_names = list(data_args.included_classes.values())
        self.metric_args = metric_args
        self.train_metrics = KeypointDetectionTaskMetric(
            task_metric_args=metric_args,
            split="train",
            class_names=class_names,
            oks_sigmas=oks_sigmas,
            loss_names=_LOSS_NAMES,
            train_loss_running_mean_window=gradient_accumulation_steps,
        )
        self.val_metrics = KeypointDetectionTaskMetric(
            task_metric_args=metric_args,
            split="val",
            class_names=class_names,
            oks_sigmas=oks_sigmas,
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
        self, fabric: Fabric, batch: KeypointDetectionBatch, step: int
    ) -> TaskStepResult:
        images = batch["image"]
        targets = get_keypoint_targets(batch)
        height, width = images.shape[-2:]
        denoising = get_keypoint_denoising_queries(
            targets=targets,
            sigmas=self.criterion.sigmas,
            num_queries=self.model.decoder.num_queries,
            num_classes=self.model.decoder.num_denoising_classes,
            image_size=(height, width),
        )
        outputs = self.model._forward_train(images, denoising=denoising)
        loss_dict = self.criterion(
            outputs, targets, denoising=denoising, world_size=fabric.world_size
        )
        total_loss = self._update_losses(
            self.train_metrics, loss_dict=loss_dict, batch_size=len(images)
        )
        if self.metric_args.train:
            _update_predictions(
                self.train_metrics,
                predictions=self._decode_outputs(outputs),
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
        self, fabric: Fabric, batch: KeypointDetectionBatch, step: int
    ) -> TaskStepResult:
        images = batch["image"]
        model = self.model if self.ema_model is None else self.ema_model.model
        with torch.no_grad():
            outputs = model._forward_train(images)  # type: ignore[operator]
            loss_dict = self.criterion(
                outputs,
                get_keypoint_targets(batch),
                denoising=None,
                world_size=fabric.world_size,
            )
        total_loss = self._update_losses(
            self.val_metrics, loss_dict=loss_dict, batch_size=len(images)
        )
        predictions = self._decode_outputs(outputs)
        _update_predictions(self.val_metrics, predictions=predictions, batch=batch)
        return TaskStepResult(
            loss=total_loss,
            log_dict={},
            metrics=self.val_metrics,
            visualization=self._get_visualization(batch, predictions=predictions),
        )

    def _update_losses(
        self,
        metrics: KeypointDetectionTaskMetric,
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
        self, outputs: dict[str, Any]
    ) -> list[KeypointDetectionPrediction]:
        """Returns predictions with normalized coordinates and internal class ids."""
        logits = outputs["pred_logits"].detach()
        return decode_keypoint_detection_output(
            raw=KeypointDetectionBatchOutput(
                logits=logits, keypoints=outputs["pred_keypoints"].detach()
            ),
            target_sizes=[(1, 1)] * len(logits),
            num_top_queries=self.model.num_top_queries,
        )

    def _get_visualization(
        self,
        batch: KeypointDetectionBatch,
        predictions: list[KeypointDetectionPrediction] | None = None,
    ) -> keypoint_detection.KeypointDetectionTaskStepVisualization:
        return keypoint_detection.KeypointDetectionTaskStepVisualization(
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

        # ECViTModelWrapper has two parts:
        #   - self.backbone  (VisionTransformer) - loaded with pretrained weights, so it
        #     gets the low backbone_lr_factor.
        #   - self.projector (nn.ModuleList of ConvNormLayer) - freshly initialized, so
        #     it is merged into the detector group to train at the full LR.
        backbone = self.model.backbone
        ecvit_wrapper = backbone._model_wrapper
        backbone_params = list(ecvit_wrapper.backbone.parameters())
        connector_params = list(ecvit_wrapper.projector.parameters())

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
        warmup_steps = no_auto(self.model_args.lr_warmup_steps)
        # LinearLR never leaves the start factor if total_iters is 0.
        start_factor = (
            self.model_args.scheduler_start_factor if warmup_steps > 0 else 1.0
        )
        return optim, LinearLR(
            optimizer=optim,
            total_iters=warmup_steps,
            start_factor=start_factor,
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
    metrics: KeypointDetectionTaskMetric,
    predictions: list[KeypointDetectionPrediction],
    batch: KeypointDetectionBatch,
) -> None:
    """Updates the metrics in pixels of the original images."""
    preds, targets = [], []
    for i, prediction in enumerate(predictions):
        width, height = batch["original_size"][i]
        size = prediction.keypoints.new_tensor([width, height])
        preds.append(
            {
                "labels": prediction.labels,
                "scores": prediction.scores,
                "keypoints": prediction.keypoints * size,
            }
        )
        targets.append(
            {
                "labels": batch["classes"][i],
                "boxes": batch["bboxes"][i] * size.repeat(2),
                "areas": batch["areas"][i] * width * height,
                "keypoints": batch["keypoints"][i] * size,
                "keypoint_visibility": batch["keypoint_visibility"][i],
            }
        )
    metrics.update_with_predictions(preds, targets)
