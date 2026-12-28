#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pytest
import torch
from pytest_mock import MockerFixture
from torch import Tensor, nn

from lightly_train._commands import benchmark_backends
from lightly_train._commands.benchmark_backends import (
    ONNXBackend,
    OpenVINOBackend,
    TensorRTBackend,
    TorchBackend,
)
from lightly_train._commands.benchmark_types import (
    BenchmarkObjectDetectionBatch,
    OpenVINOBackendArgs,
    TimingMethod,
    TorchBackendArgs,
)
from lightly_train._pre_post_processing.object_detection import (
    ObjectDetectionBatchOutput,
    ObjectDetectionMetadata,
    ObjectDetectionPostprocessor,
    ObjectDetectionPrediction,
    ObjectDetectionPreprocessor,
    ObjectDetectionSAHIConfig,
)
from lightly_train._task_models.ltdetr_object_detection.task_model import (
    LTDETRObjectDetection,
)
from lightly_train._task_models.picodet_object_detection.task_model import (
    PicoDetObjectDetection,
)
from lightly_train._task_models.task_model import TaskModel
from lightly_train._torch_testing import TORCH_CPU_HALF_CONV2D_AVAILABLE


class _RecordingPostprocessor(ObjectDetectionPostprocessor):
    def __init__(self) -> None:
        super().__init__(num_top_queries=1, internal_class_to_class=torch.tensor([0]))
        self.raw_inputs: list[ObjectDetectionBatchOutput] = []
        self.metadata: list[Sequence[ObjectDetectionMetadata]] = []

    def postprocess(  # type: ignore[override]
        self,
        raw: ObjectDetectionBatchOutput,
        metadata: Sequence[ObjectDetectionMetadata],
        threshold: float,
    ) -> list[ObjectDetectionPrediction]:
        self.raw_inputs.append(raw)
        self.metadata.append(metadata)
        return []


class _FakeModel(TaskModel):
    def __init__(self, output_dtype: torch.dtype = torch.float32) -> None:
        super().__init__(init_args={"self": self, "__class__": type(self)})
        self.norm = nn.BatchNorm1d(1)
        self.output_dtype = output_dtype
        self.input_dtypes: list[torch.dtype] = []

    def forward(self, images: Tensor) -> Any:
        self.input_dtypes.append(images.dtype)
        num_rows = images.shape[0]
        return ObjectDetectionBatchOutput(
            logits=torch.zeros(num_rows, 1, 1, dtype=self.output_dtype),
            boxes=torch.zeros(num_rows, 1, 4, dtype=self.output_dtype),
        )


def _preprocessor() -> ObjectDetectionPreprocessor:
    return ObjectDetectionPreprocessor(
        image_size=(8, 8), image_normalize=None, expected_input_channels=3
    )


def _torch_backend(
    model: TaskModel,
    device: str = "cpu",
    compile: bool = False,
    precision: Any = "32-true",
    sahi_config: ObjectDetectionSAHIConfig | None = None,
) -> TorchBackend:
    return TorchBackend(
        model=model,
        backend_args=TorchBackendArgs(compile=compile, precision=precision),
        device=torch.device(device),
        preprocessor=_preprocessor(),
        postprocessor=_RecordingPostprocessor(),
        sahi_config=sahi_config,
    )


def _batch(*sizes: tuple[int, int]) -> BenchmarkObjectDetectionBatch:
    sizes = sizes or ((8, 8),)
    return {
        "image_path": [f"{i}.png" for i in range(len(sizes))],
        "image": [torch.zeros(3, h, w, dtype=torch.uint8) for h, w in sizes],
        "bboxes": [torch.zeros(0, 4) for _ in sizes],
        "classes": [torch.zeros(0, dtype=torch.long) for _ in sizes],
        "original_size": [(w, h) for h, w in sizes],
    }


def _postprocessor(backend: Any) -> _RecordingPostprocessor:
    return backend.postprocessor  # type: ignore[no-any-return]


class TestObjectDetectionBackend:
    def test_timing_method__cpu(self) -> None:
        assert _torch_backend(_FakeModel()).timing_method == TimingMethod.WALL_CLOCK

    def test_run_batch__preprocesses_images(self) -> None:
        model = _FakeModel()
        backend = _torch_backend(model)

        backend.run_batch(_batch((8, 8), (16, 12)))

        assert model.input_dtypes == [torch.float32]
        (raw,) = _postprocessor(backend).raw_inputs
        assert raw.logits.shape[0] == 2
        (metadata,) = _postprocessor(backend).metadata
        assert metadata == [
            ObjectDetectionMetadata(orig_h=8, orig_w=8),
            ObjectDetectionMetadata(orig_h=16, orig_w=12),
        ]

    def test_run_batch__sahi(self) -> None:
        backend = _torch_backend(
            _FakeModel(),
            sahi_config=ObjectDetectionSAHIConfig(
                overlap=0.2, nms_iou_threshold=0.3, global_local_iou_threshold=0.1
            ),
        )

        backend.run_batch(_batch((16, 16), (16, 16)))

        (raw,) = _postprocessor(backend).raw_inputs
        (metadata,) = _postprocessor(backend).metadata
        assert all(item.tiling is not None for item in metadata)
        assert raw.logits.shape[0] == sum(item.num_rows for item in metadata)
        assert raw.logits.shape[0] > 2

    def test_run_batch__pads_static_batch(self, mocker: MockerFixture) -> None:
        model = _FakeModel()
        backend = _torch_backend(model)
        backend.static_batch_size = 4
        forward = mocker.spy(model, "forward")

        backend.run_batch(_batch((8, 8), (8, 8), (8, 8)))

        assert forward.call_args.args[0].shape[0] == 4
        (raw,) = _postprocessor(backend).raw_inputs
        assert raw.logits.shape[0] == 3
        assert raw.boxes.shape[0] == 3

    def test_run_batch__decodes_in_fp32(self) -> None:
        backend = _torch_backend(_FakeModel(output_dtype=torch.bfloat16))

        backend.run_batch(_batch())

        (raw,) = _postprocessor(backend).raw_inputs
        assert raw.logits.dtype == torch.float32
        assert raw.boxes.dtype == torch.float32

    def test_run_batch__syncs_around_forward(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[str] = []
        model = _FakeModel()
        backend = _torch_backend(model)
        monkeypatch.setattr(
            benchmark_backends, "_synchronize", lambda device: calls.append("sync")
        )
        forward = model.forward

        def recording_forward(images: Tensor) -> Any:
            calls.append("forward")
            return forward(images)

        monkeypatch.setattr(model, "forward", recording_forward)

        backend.run_batch(_batch())

        assert calls == ["sync", "forward", "sync"]

    def test_call(self, mocker: MockerFixture) -> None:
        backend = _torch_backend(_FakeModel())
        forward = mocker.spy(backend, "forward")
        images = torch.zeros(1, 3, 8, 8)

        backend(images)

        forward.assert_called_once_with(images)

    @pytest.mark.gpu
    def test_run_batch__cuda_event(self) -> None:
        backend = _torch_backend(_FakeModel(), device="cuda")

        _, time_forward = backend.run_batch(_batch())

        assert backend.timing_method == TimingMethod.CUDA_EVENT
        assert time_forward > 0


class TestTorchBackend:
    def test_init__sets_eval_mode(self) -> None:
        model = _FakeModel().train()

        _torch_backend(model)

        assert not model.training
        assert not model.norm.training

    def test_init__compile(self) -> None:
        model = _FakeModel()

        backend = _torch_backend(model, compile=True)

        assert backend.model is not model

    def test_run_batch__true_precision(self) -> None:
        model = _FakeModel()
        backend = _torch_backend(model, precision="bf16-true")

        backend.run_batch(_batch())

        assert model.norm.weight.dtype == torch.bfloat16
        assert model.input_dtypes == [torch.bfloat16]

    @pytest.mark.requires(TORCH_CPU_HALF_CONV2D_AVAILABLE)
    @pytest.mark.parametrize("decoder_name", ["rtdetrv2", "dfine"])
    @pytest.mark.parametrize("precision", ["16-true", "bf16-true"])
    def test_forward__true_precision_ltdetr(
        self, precision: str, decoder_name: Literal["rtdetrv2", "dfine"]
    ) -> None:
        model = LTDETRObjectDetection(
            model_name="dinov3/vitt16-notpretrained-ltdetr",
            classes={0: "class_0", 1: "class_1"},
            image_size=(256, 256),
            decoder_name=decoder_name,
            load_weights=False,
        )
        backend = _torch_backend(model, precision=precision)

        with torch.no_grad():
            raw = backend(torch.zeros(1, 3, 256, 256, dtype=backend.input_dtype))

        assert raw.boxes.shape == (1, 300, 4)
        assert raw.boxes.isfinite().all()
        assert raw.logits.isfinite().all()

    @pytest.mark.parametrize(
        "precision, expected_dtype",
        [
            ("32-true", None),
            ("16-true", None),
            ("bf16-true", None),
            ("16-mixed", torch.float16),
            ("bf16-mixed", torch.bfloat16),
        ],
    )
    def test_forward__autocast(
        self,
        precision: str,
        expected_dtype: torch.dtype | None,
        mocker: MockerFixture,
    ) -> None:
        backend = _torch_backend(_FakeModel(), precision=precision)
        autocast = mocker.patch("torch.autocast")

        backend(torch.zeros(1, 3, 8, 8))

        if expected_dtype is None:
            autocast.assert_called_once_with(device_type="cpu", enabled=False)
        else:
            autocast.assert_called_once_with(device_type="cpu", dtype=expected_dtype)


class TestONNXBackend:
    def test_forward__cpu(self) -> None:
        class _Session:
            def run(self, output_names: list[str], input_feed: dict[str, Any]) -> Any:
                (images,) = input_feed.values()
                num_rows = images.shape[0]
                return [
                    np.zeros((num_rows, 1, 1), dtype=np.float32),
                    np.ones((num_rows, 1, 4), dtype=np.float32),
                ]

        backend = object.__new__(ONNXBackend)
        backend._stream = None
        backend.session = _Session()
        backend.input_name = "images"
        backend.output_names = ["logits", "boxes"]

        raw = backend(torch.zeros(2, 3, 8, 8))

        assert raw.logits.shape == (2, 1, 1)
        assert torch.equal(raw.boxes, torch.ones(2, 1, 4))


class TestOpenVINOBackend:
    def test_init__unsupported_model(self, tmp_path: Path) -> None:
        with pytest.raises(TypeError, match="does not support OpenVINO export"):
            OpenVINOBackend(
                model=_FakeModel(),
                backend_args=OpenVINOBackendArgs(),
                batch_size=1,
                out_dir=tmp_path,
                device=torch.device("cpu"),
                preprocessor=_preprocessor(),
                postprocessor=_RecordingPostprocessor(),
            )

    @pytest.mark.requires("openvino")
    @pytest.mark.parametrize(
        "device",
        [
            pytest.param("cuda", marks=pytest.mark.gpu),
            pytest.param(
                "mps",
                marks=pytest.mark.skipif(
                    not torch.backends.mps.is_available(), reason="MPS not available"
                ),
            ),
        ],
    )
    def test_init__keeps_model_on_one_device(
        self, tmp_path: Path, mocker: MockerFixture, device: str
    ) -> None:
        mocker.patch("openvino.Core")
        mocker.patch.object(PicoDetObjectDetection, "export_openvino")
        model = PicoDetObjectDetection(
            model_name="picodet/s-416",
            image_size=(128, 128),
            num_classes=2,
            classes={0: "class_0", 1: "class_1"},
            load_weights=False,
        ).to(device)

        OpenVINOBackend(
            model=model,
            backend_args=OpenVINOBackendArgs(),
            batch_size=1,
            out_dir=tmp_path,
            device=torch.device("cpu"),
            preprocessor=_preprocessor(),
            postprocessor=model.postprocessor,
        )

        tensors = [*model.parameters(), *model.buffers()]
        assert {tensor.device.type for tensor in tensors} == {"cpu"}

    def test_forward(self) -> None:
        def compiled_model(inputs: dict[str, Any]) -> dict[str, Any]:
            num_rows = inputs["images"].shape[0]
            return {
                "boxes": np.ones((num_rows, 1, 4), dtype=np.float32),
                "logits": np.zeros((num_rows, 1, 1), dtype=np.float32),
            }

        backend = object.__new__(OpenVINOBackend)
        backend.compiled_model = compiled_model

        raw = backend(torch.zeros(2, 3, 8, 8))

        assert raw.logits.shape == (2, 1, 1)
        assert torch.equal(raw.boxes, torch.ones(2, 1, 4))


class TestTensorRTBackend:
    def _backend(self, mocker: MockerFixture) -> TensorRTBackend:
        backend = object.__new__(TensorRTBackend)
        backend.context = mocker.MagicMock()
        backend.input_name = "images"
        backend.input_shape = [-1, 3, 8, 8]
        backend.max_batchsize = 4
        backend.output_names = []
        backend.output_buffers = {}
        backend.device = torch.device("cpu")
        return backend

    def test_setup_forward__too_many_rows(self, mocker: MockerFixture) -> None:
        backend = self._backend(mocker)
        backend.context.set_input_shape.return_value = False

        with pytest.raises(ValueError, match="at most 4 input rows.*has 5"):
            backend.setup_forward(torch.zeros(5, 3, 8, 8))

    def test_forward__failure(self, mocker: MockerFixture) -> None:
        backend = self._backend(mocker)
        backend.context.execute_async_v3.return_value = False
        mocker.patch("torch.cuda.current_stream")

        with pytest.raises(RuntimeError, match="TensorRT inference failed"):
            backend(torch.zeros(1, 3, 8, 8))
