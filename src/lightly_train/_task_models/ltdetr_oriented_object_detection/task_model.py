#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any, Literal

import torch
from PIL.Image import Image as PILImage
from torch import Tensor
from typing_extensions import Self, override

from lightly_train._export.export import assert_query_outputs_close
from lightly_train._export.export_coreml import CoreMLExportMixin
from lightly_train._export.export_migraphx import MIGraphXExportMixin
from lightly_train._export.export_onnx import ONNXExportPrecisionPolicy
from lightly_train._export.export_openvino import (
    OpenVINOExportMixin,
    OpenVINOExportPolicy,
)
from lightly_train._export.export_tensorrt import (
    TensorRTExportMixin,
    TensorRTExportPolicy,
    TensorRTInt8Policy,
)
from lightly_train._models import package_helpers
from lightly_train._models.dinov3.dinov3_package import DINOV3_PACKAGE
from lightly_train._models.dinov3.dinov3_src.models.vision_transformer import (
    DinoVisionTransformer,
)
from lightly_train._models.dinov3.dinov3_vit import DINOv3ViTModelWrapper
from lightly_train._pre_post_processing.object_detection import (
    ObjectDetectionPreprocessor,
)
from lightly_train._pre_post_processing.oriented_object_detection import (
    OrientedObjectDetectionBatchOutput,
    OrientedObjectDetectionPostprocessor,
    OrientedObjectDetectionPrediction,
)
from lightly_train._task_models.ltdetr_components.config import LTDETRConfig
from lightly_train._task_models.ltdetr_components.denoising import DenoisingQueries
from lightly_train._task_models.ltdetr_components.dino_vit_wrapper import DINOSTAs
from lightly_train._task_models.ltdetr_components.hybrid_encoder import (
    HybridEncoder,
)
from lightly_train._task_models.ltdetr_components.rtdetrv2_obb_decoder import (
    RTDETRTransformerv2OBB,
)
from lightly_train._task_models.ltdetr_oriented_object_detection.config import (
    LTDETR_OBB_MODEL_REGISTRY,
)
from lightly_train._task_models.task_model import TaskModel
from lightly_train._task_models.task_model_io import BaseModelOutput, ModelInputSpec
from lightly_train.types import PathLike

logger = logging.getLogger(__name__)


class LTDETROrientedObjectDetection(
    TaskModel,
    MIGraphXExportMixin,
    TensorRTExportMixin,
    OpenVINOExportMixin,
    CoreMLExportMixin,
):
    model_suffix = "ltdetr-obb"

    def __init__(
        self,
        *,
        model_name: str,
        classes: dict[int, str],
        image_size: tuple[int, int],
        patch_size: int | None = None,
        image_normalize: dict[str, tuple[float, ...]] | None = None,
        backbone_freeze: bool = False,
        backbone_weights: PathLike | None = None,
        backbone_args: dict[str, Any] | None = None,
        load_weights: bool = True,
    ) -> None:
        """Create an LTDETR oriented object detection task model.

        Args:
            model_name:
                The model name. For example ``"dinov3/vitl16-sat493m-ltdetr-obb"``.
            classes:
                A dict mapping class IDs to class names.
            image_size:
                The input image size.
            patch_size:
                Override for the backbone patch size used in ``resolve_auto``
                (stride computation). If None, the value from the model config's
                ``backbone_args`` is used.
            image_normalize:
                A dict containing normalization statistics with the keys ``"mean"``
                and ``"std"``.
            backbone_freeze:
                Whether to freeze the backbone during training.
            backbone_weights:
                Path to the backbone weights.
            backbone_args:
                Additional arguments merged into the backbone model args (override
                config defaults).
            load_weights:
                If False, then no pretrained weights are loaded.
        """
        # Store init_args for checkpointing.
        super().__init__(init_args=locals(), ignore_args={"load_weights"})

        config: LTDETRConfig = LTDETR_OBB_MODEL_REGISTRY.get(alias=model_name)()

        _, short_backbone = package_helpers.parse_model_name(config.backbone_name)
        self._config = config
        self.image_size = image_size
        self.classes = classes
        self.backbone_freeze = backbone_freeze

        if backbone_freeze:
            config.backbone_wrapper.finetune = False

        # Use the config's baked-in patch_size unless the caller overrides it.
        if patch_size is None:
            patch_size = config.backbone_args.get("patch_size")
        else:
            config.backbone_args["patch_size"] = patch_size
        config.resolve_auto(patch_size=patch_size)

        # Internally, the model processes classes as contiguous integers starting at 0.
        # This list maps the internal class id to the class id in `classes`.
        internal_class_to_class = list(self.classes.keys())

        # Efficient lookup for converting internal class IDs to class IDs.
        # Registered as buffer to be automatically moved to the correct device.
        self.internal_class_to_class: Tensor
        self.register_buffer(
            "internal_class_to_class",
            torch.tensor(internal_class_to_class, dtype=torch.long),
            persistent=False,  # No need to save it in the state dict.
        )
        self.included_classes: dict[int, str] = {
            internal_class_id: class_name
            for internal_class_id, class_name in enumerate(self.classes.values())
        }

        self.image_normalize = image_normalize
        self._expected_input_channels = 3

        # Build backbone model args: start from config defaults, then apply overrides.
        backbone_model_args: dict[str, Any] = dict(config.backbone_args)
        if backbone_args is not None:
            backbone_model_args.update(backbone_args)
        if backbone_model_args.get("in_chans", 3) != 3:
            raise ValueError(
                "LT-DETR oriented object detection only supports RGB images but "
                f"in_chans is {backbone_model_args['in_chans']}."
            )
        if backbone_weights is not None:
            backbone_model_args["weights"] = str(backbone_weights)
        backbone = DINOV3_PACKAGE.get_model(
            model_name=short_backbone,
            model_args=backbone_model_args,
            load_weights=load_weights,
        )
        assert isinstance(backbone, DinoVisionTransformer)
        self.backbone: DINOSTAs = DINOSTAs(
            model_wrapper=DINOv3ViTModelWrapper(backbone),
            **config.backbone_wrapper.model_dump(exclude={"conv_inplane_factor"}),
        )

        self.encoder: HybridEncoder = HybridEncoder(
            **config.hybrid_encoder.model_dump()
        )

        transformer_cfg = config.transformer.model_dump(exclude={"decoder_name"})
        transformer_cfg["num_classes"] = len(self.classes)
        self.decoder = RTDETRTransformerv2OBB(  # type: ignore[no-untyped-call]
            **transformer_cfg, eval_spatial_size=self.image_size
        )

        self.num_top_queries: int = config.rtdetr_postprocessor.num_top_queries

        self.preprocessor = ObjectDetectionPreprocessor(
            image_size=self.image_size,
            image_normalize=self.image_normalize,
            expected_input_channels=self._expected_input_channels,
        )
        self.postprocessor = OrientedObjectDetectionPostprocessor(
            image_size=self.image_size,
            num_top_queries=self.num_top_queries,
            internal_class_to_class=self.internal_class_to_class,
        )
        self._deployed = False

        if self.backbone_freeze:
            self.freeze_backbone()

    @override
    @classmethod
    def is_supported_model(cls, model: str) -> bool:
        return model in LTDETR_OBB_MODEL_REGISTRY.list_aliases()

    @classmethod
    def list_model_names(cls) -> list[str]:
        return LTDETR_OBB_MODEL_REGISTRY.list_model_names()

    @property
    def model_input_spec(self) -> ModelInputSpec:
        return self._config.model_input_spec(
            image_size=self.image_size,
            input_channels=self._expected_input_channels,
        )

    @property
    def onnx_export_precision_policy(self) -> ONNXExportPrecisionPolicy:
        return ONNXExportPrecisionPolicy(fp32_onnx_op_types=("Softmax", "MatMul"))

    def tensorrt_export_policy(
        self, precision: Literal["fp32", "fp16"]
    ) -> TensorRTExportPolicy:
        return self._config.tensorrt_export_policy(precision=precision)

    def tensorrt_int8_policy(self) -> TensorRTInt8Policy:
        return self._config.tensorrt_int8_policy()

    def openvino_export_policy(self) -> OpenVINOExportPolicy:
        return self._config.openvino_export_policy()

    def preprocess_calibration_image(self, image: PathLike) -> dict[str, Tensor]:
        images, _ = self.preprocessor.preprocess(
            [image], device=torch.device("cpu"), dtype=torch.float32
        )
        return {"images": images}

    def verify_export_outputs(
        self,
        *,
        torch_outputs: BaseModelOutput,
        exported_outputs: BaseModelOutput,
    ) -> None:
        assert_query_outputs_close(
            torch_outputs=torch_outputs, exported_outputs=exported_outputs
        )

    def forward(self, images: Tensor) -> OrientedObjectDetectionBatchOutput:
        x = self.backbone(images)
        x = self.encoder(x)
        raw = self.decoder(x)
        return OrientedObjectDetectionBatchOutput(
            logits=raw["pred_logits"],
            boxes=raw["pred_boxes"],
        )

    def _forward_train(
        self, x: Tensor, denoising: DenoisingQueries | None = None
    ) -> dict[str, Any]:
        x = self.backbone(x)
        x = self.encoder(x)
        out: dict[str, Any] = self.decoder(x, denoising=denoising)
        return out

    def freeze_backbone(self) -> None:
        self.backbone.eval()
        self.backbone.requires_grad_(False)

    @property
    def is_deploy_mode(self) -> bool:
        return self._deployed

    def deploy(self) -> Self:
        self.eval()
        if self._deployed:
            return self
        for m in self.modules():
            if hasattr(m, "convert_to_deploy"):
                m.convert_to_deploy()  # type: ignore[operator]
        self._deployed = True
        return self

    def load_train_state_dict(
        self, state_dict: dict[str, Any], strict: bool = True, assign: bool = False
    ) -> Any:
        """Load the state dict from a training checkpoint.

        Loads the EMA weights if available, otherwise falls back to the model weights.
        """
        has_ema_weights = any(k.startswith("ema_model.model.") for k in state_dict)
        prefix = "ema_model.model." if has_ema_weights else "model."
        new_state_dict = {
            name[len(prefix) :]: param
            for name, param in state_dict.items()
            if name.startswith(prefix)
        }
        return self.load_state_dict(new_state_dict, strict=strict, assign=assign)

    @torch.no_grad()
    def predict_batch(
        self,
        images: Sequence[PathLike | PILImage | Tensor],
        threshold: float = 0.6,
    ) -> list[OrientedObjectDetectionPrediction]:
        """Run inference on a batch of images and return per-image predictions.

        Args:
            images:
                Sequence of input images. Each can be a path, a PIL image, or a
                tensor of shape (C, H, W).
            threshold:
                Score threshold to filter low-confidence predictions. Predictions
                with scores <= threshold are discarded.

        Returns:
            A list with one :class:`OrientedObjectDetectionPrediction` per input image.
        """
        first_param = next(self.parameters())
        batch, metadata = self.preprocessor.preprocess(
            images, device=first_param.device, dtype=first_param.dtype
        )
        self._track_inference()
        if self.training or not self.is_deploy_mode:
            self.deploy()
        return self.postprocessor.postprocess(
            raw=self(batch), metadata=metadata, threshold=threshold
        )

    @torch.no_grad()
    def predict(
        self, image: PathLike | PILImage | Tensor, threshold: float = 0.6
    ) -> OrientedObjectDetectionPrediction:
        """Run inference on a single image and return task-specific predictions.

        Args:
            image:
                Input image. Can be a path, a PIL image, or a tensor of shape (C, H, W).
            threshold:
                Score threshold to filter low-confidence predictions. Predictions with
                scores <= threshold are discarded.

        Returns:
            A :class:`OrientedObjectDetectionPrediction`.
        """
        return self.predict_batch([image], threshold=threshold)[0]

    @torch.no_grad()
    def export_onnx(
        self,
        out: PathLike,
        *,
        precision: Literal["fp32", "fp16"] = "fp32",
        batch_size: int = 1,
        dynamic_batch_size: bool = True,
        opset_version: int | None = None,
        simplify: bool = True,
        verify: bool = True,
        format_args: dict[str, Any] | None = None,
        shape_overrides: dict[str, tuple[int | None, ...]] | None = None,
    ) -> None:
        """Export the model to ONNX.

        The exported graph returns raw class logits and normalized oriented
        boxes. Preprocessing and postprocessing are not part of the graph.

        Args:
            out:
                Path where the ONNX model will be written.
            precision:
                Precision for the ONNX model. Either "fp32", or "fp16".
            batch_size:
                Batch size for the ONNX input when ``dynamic_batch_size`` is False.
            dynamic_batch_size:
                If True, the ONNX graph will have a dynamic batch dimension.
            opset_version:
                ONNX opset version to target. Must be at least 18. If None, PyTorch's
                default opset is used.
            simplify:
                If True, run onnxslim to simplify and overwrite the exported model.
            verify:
                If True, validate the ONNX file and compare outputs to a float32 CPU
                reference forward pass.
            format_args:
                Optional extra keyword arguments forwarded to ``torch.onnx.export``.
            shape_overrides:
                Reserved for compatibility with the shared ONNX export interface.
                Custom shape overrides are not supported for LT-DETR oriented
                object detection.

        Raises:
            ValueError:
                If ``shape_overrides`` is not None or ``opset_version`` is below 18.
        """
        if shape_overrides is not None:
            raise ValueError(
                "shape_overrides is not supported for LT-DETR oriented object "
                "detection."
            )

        super().export_onnx(
            out,
            precision=precision,
            batch_size=batch_size,
            dynamic_batch_size=dynamic_batch_size,
            opset_version=opset_version,
            simplify=simplify,
            verify=verify,
            format_args=format_args,
        )
