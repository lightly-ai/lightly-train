#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from torch import Tensor
from torch.nn import Module
from typing_extensions import override

from lightly_train import _torch_helpers
from lightly_train._commands.benchmark_types import (
    BenchmarkObjectDetectionBatch,
    ExportPrecision,
    ONNXBackendArgs,
    OpenVINOBackendArgs,
    TensorRTBackendArgs,
    TimingMethod,
    TorchBackendArgs,
)
from lightly_train._export.export_openvino import OpenVINOExportMixin
from lightly_train._export.export_tensorrt import TensorRTExportMixin
from lightly_train._pre_post_processing.object_detection import (
    ObjectDetectionBatchOutput,
    ObjectDetectionPostprocessor,
    ObjectDetectionPrediction,
    ObjectDetectionPreprocessor,
    ObjectDetectionSAHIConfig,
)
from lightly_train._task_models.task_model import TaskModel


class ObjectDetectionBackend(ABC):
    """Runs benchmark batches through one inference runtime.

    Pre- and postprocessing use the model's own preprocessor and postprocessor. Only
    the forward pass is timed.
    """

    def __init__(
        self,
        *,
        preprocessor: ObjectDetectionPreprocessor,
        postprocessor: ObjectDetectionPostprocessor,
        device: torch.device,
        input_dtype: torch.dtype,
        threshold: float = 0.0,
        sahi_config: ObjectDetectionSAHIConfig | None = None,
    ) -> None:
        """
        Args:
            preprocessor: The model's preprocessor.
            postprocessor: The model's postprocessor.
            device: Device for pre- and postprocessing and the runtime's input and
                output tensors.
            input_dtype: Dtype the model input is cast to.
            threshold: Detections with a score <= threshold are discarded.
            sahi_config: If given, every image is tiled.
        """
        self.preprocessor = preprocessor
        self.postprocessor = postprocessor.to(device)
        self.device = device
        self.input_dtype = input_dtype
        self.threshold = threshold
        self.sahi_config = sahi_config
        # Fixed number of input rows of the runtime. None if the batch size is
        # dynamic. Smaller batches are padded.
        self.static_batch_size: int | None = None

    @property
    @abstractmethod
    def stream(self) -> torch.cuda.Stream | None:
        """CUDA stream the whole batch runs on. None uses the current stream."""

    @property
    def timing_method(self) -> TimingMethod:
        if self.device.type == "cuda":
            return TimingMethod.CUDA_EVENT
        return TimingMethod.WALL_CLOCK

    def run_batch(
        self, batch: BenchmarkObjectDetectionBatch
    ) -> tuple[list[ObjectDetectionPrediction], float]:
        """Run one batch.

        Returns:
            The per-image predictions and the forward time in seconds.
        """
        stream = self.stream
        if stream is None:
            return self._run_batch(batch)
        with torch.cuda.stream(stream):
            result = self._run_batch(batch)
        # The predictions are used on other streams after this returns.
        stream.synchronize()  # type: ignore[no-untyped-call]
        return result

    @abstractmethod
    def setup_forward(self, images: Tensor) -> None:
        """Bind the batch to the runtime. Runs before the forward pass, not timed."""

    def __call__(self, images: Tensor) -> ObjectDetectionBatchOutput:
        return self.forward(images)

    @abstractmethod
    def forward(self, images: Tensor) -> ObjectDetectionBatchOutput:
        """Run inference and return the raw outputs. Timed.

        GPU work must be queued on the current CUDA stream.
        """

    def _run_batch(
        self, batch: BenchmarkObjectDetectionBatch
    ) -> tuple[list[ObjectDetectionPrediction], float]:
        images, metadata = self.preprocessor.preprocess(
            batch["image"],
            device=self.device,
            dtype=torch.float32,
            sahi_config=self.sahi_config,
        )
        images = images.to(self.input_dtype)
        num_rows = images.shape[0]
        if self.static_batch_size is not None and num_rows < self.static_batch_size:
            # The partial last batch of a static batch size export.
            padding = images.new_zeros(
                (self.static_batch_size - num_rows, *images.shape[1:])
            )
            images = torch.cat([images, padding])
        # Runtimes that bind the input by data pointer need a contiguous tensor.
        images = images.contiguous()
        self.setup_forward(images)
        if self.timing_method == TimingMethod.CUDA_EVENT:
            stream = torch.cuda.current_stream(self.device)
            start = torch.cuda.Event(enable_timing=True)  # type: ignore[no-untyped-call]
            end = torch.cuda.Event(enable_timing=True)  # type: ignore[no-untyped-call]
            start.record(stream)  # type: ignore[no-untyped-call]
            raw_outputs = self(images)
            end.record(stream)  # type: ignore[no-untyped-call]
            end.synchronize()
            time_forward: float = start.elapsed_time(end) / 1000  # type: ignore[no-untyped-call]
        else:
            # Sync before starting the clock so that queued preprocessing is not
            # timed.
            _synchronize(self.device)
            start_forward = time.perf_counter()
            raw_outputs = self(images)
            _synchronize(self.device)
            time_forward = time.perf_counter() - start_forward
        if raw_outputs.logits.shape[0] != num_rows:
            raw_outputs = ObjectDetectionBatchOutput(
                **{name: value[:num_rows] for name, value in raw_outputs.items()}
            )
        predictions = self.postprocessor.postprocess(
            # Decode in fp32 for every runtime precision.
            raw=raw_outputs.to(torch.float32),
            metadata=metadata,
            threshold=self.threshold,
        )
        return predictions, time_forward


class TorchBackend(ObjectDetectionBackend):
    """Runs the model in PyTorch."""

    def __init__(
        self,
        model: TaskModel,
        backend_args: TorchBackendArgs,
        device: torch.device,
        preprocessor: ObjectDetectionPreprocessor,
        postprocessor: ObjectDetectionPostprocessor,
        threshold: float = 0.0,
        sahi_config: ObjectDetectionSAHIConfig | None = None,
    ) -> None:
        super().__init__(
            preprocessor=preprocessor,
            postprocessor=postprocessor,
            device=device,
            input_dtype=backend_args.precision.dtype(),
            threshold=threshold,
            sahi_config=sahi_config,
        )
        self.backend_args = backend_args
        self.autocast_dtype = backend_args.precision.autocast_dtype()

        model = model.to(device)
        # Deploy before casting, so that fused weights are computed in float32.
        model.deploy()
        model = model.to(self.input_dtype)
        self.model: Module = model
        if backend_args.compile:
            self.model = cast(Module, torch.compile(self.model))

    @property
    @override
    def stream(self) -> torch.cuda.Stream | None:
        return None

    @override
    def setup_forward(self, images: Tensor) -> None:
        pass

    @override
    def forward(self, images: Tensor) -> ObjectDetectionBatchOutput:
        autocast = (
            _torch_helpers.autocast_disabled(self.device.type)
            if self.autocast_dtype is None
            else torch.autocast(device_type=self.device.type, dtype=self.autocast_dtype)
        )
        with autocast:
            raw_outputs = self.model(images)
        return cast(ObjectDetectionBatchOutput, raw_outputs)


class ONNXBackend(ObjectDetectionBackend):
    """Exports the model to ONNX and runs it with ONNX Runtime.

    CUDA and TensorRT providers run on a dedicated CUDA stream with inputs and outputs
    bound to device tensors.
    """

    def __init__(
        self,
        model: TaskModel,
        backend_args: ONNXBackendArgs,
        batch_size: int,
        out_dir: Path,
        device: torch.device,
        preprocessor: ObjectDetectionPreprocessor,
        postprocessor: ObjectDetectionPostprocessor,
        threshold: float = 0.0,
        sahi_config: ObjectDetectionSAHIConfig | None = None,
    ) -> None:
        import onnxruntime as ort

        # Export from CPU to keep the trace off the benchmarked device. Runs before
        # super().__init__(), which moves the postprocessor, a submodule of the
        # model, to the device.
        model.to("cpu")
        export_kwargs = (
            dict(backend_args.export_args) if backend_args.export_args else {}
        )
        export_kwargs.setdefault("verify", False)
        export_kwargs["precision"] = backend_args.precision.export_precision()
        static_batch = not export_kwargs.get("dynamic_batch_size", True)
        if static_batch:
            export_kwargs["batch_size"] = batch_size
        # export_onnx is defined on subclasses, not on the base TaskModel.
        model.export_onnx(out=out_dir / "model.onnx", **export_kwargs)  # type: ignore[operator]

        uses_cuda = backend_args.provider.uses_cuda()
        super().__init__(
            preprocessor=preprocessor,
            postprocessor=postprocessor,
            device=device if uses_cuda else torch.device("cpu"),
            input_dtype=backend_args.precision.dtype(),
            threshold=threshold,
            sahi_config=sahi_config,
        )
        if static_batch:
            self.static_batch_size = batch_size

        providers = backend_args.provider.execution_providers()
        available = set(ort.get_available_providers())
        missing = [p for p in providers if p not in available]
        if missing:
            raise RuntimeError(
                f"ONNX provider '{backend_args.provider.value}' requires {missing} but only "
                f"{sorted(available)} are available."
            )

        self._stream: torch.cuda.Stream | None = None
        provider_options: list[dict[str, Any]] = [{} for _ in providers]
        if uses_cuda:
            self._stream = torch.cuda.Stream(device=self.device)  # type: ignore[no-untyped-call]
            device_id = self.device.index if self.device.index is not None else 0
            for p, opts in zip(providers, provider_options):
                if p == "CPUExecutionProvider":
                    continue
                opts["device_id"] = device_id
                # Run on the benchmark stream, so preprocessing, CUDA events, and
                # inference are ordered.
                opts["user_compute_stream"] = str(self._stream.cuda_stream)
                if p == "CUDAExecutionProvider":
                    # The TensorRT EP rejects this option and drops out of the session.
                    opts["has_user_compute_stream"] = "1"
                if p == "TensorrtExecutionProvider":
                    opts["trt_detailed_build_log"] = True

        sess_options = ort.SessionOptions()
        sess_options.log_severity_level = 2  # 0=Verbose, 1=Info, 2=Warning, 3=Error
        self.session = ort.InferenceSession(
            str(out_dir / "model.onnx"),
            sess_options=sess_options,
            providers=providers,
            provider_options=provider_options,
        )

        # Fail instead of silently falling back to another provider.
        active_providers = self.session.get_providers()
        expected_provider = providers[0]
        if expected_provider not in active_providers:
            raise RuntimeError(
                f"ONNX provider '{backend_args.provider.value}' failed to initialize. "
                f"Requested {expected_provider} but session is using {active_providers}. "
                f"Make sure the required libraries are installed and on LD_LIBRARY_PATH. "
                f"For pip-installed TensorRT, try: "
                f'LD_LIBRARY_PATH=$(python -c "import tensorrt_libs; print(tensorrt_libs.__path__[0])") '
                f"<your command>"
            )

        self.input_name = self.session.get_inputs()[0].name
        self.outputs = self.session.get_outputs()
        self.output_names = [o.name for o in self.outputs]
        # Filled by setup_forward for CUDA providers.
        self.binding: Any = None
        self.output_buffers: dict[str, Tensor] = {}

    @property
    @override
    def stream(self) -> torch.cuda.Stream | None:
        return self._stream

    @override
    def setup_forward(self, images: Tensor) -> None:
        if self._stream is None:
            return
        device_id = self.device.index if self.device.index is not None else 0
        binding = self.session.io_binding()
        binding.bind_input(
            name=self.input_name,
            device_type="cuda",
            device_id=device_id,
            element_type=_torch_to_numpy_dtype(images.dtype),
            shape=tuple(images.shape),
            buffer_ptr=images.data_ptr(),
        )
        # Outputs are allocated here to keep the allocation out of the timed forward.
        self.output_buffers = {}
        for output in self.outputs:
            if any(not isinstance(dim, int) for dim in output.shape[1:]):
                raise ValueError(
                    f"ONNX output '{output.name}' has a dynamic non-batch dimension "
                    f"{output.shape}, which the benchmark cannot preallocate."
                )
            shape = [images.shape[0]] + list(output.shape[1:])
            dtype = _ONNX_TO_TORCH_DTYPES[output.type]
            buffer = torch.empty(shape, dtype=dtype, device=self.device)
            binding.bind_output(
                name=output.name,
                device_type="cuda",
                device_id=device_id,
                element_type=_torch_to_numpy_dtype(dtype),
                shape=tuple(shape),
                buffer_ptr=buffer.data_ptr(),
            )
            self.output_buffers[output.name] = buffer
        self.binding = binding

    @override
    def forward(self, images: Tensor) -> ObjectDetectionBatchOutput:
        if self._stream is None:
            raw_outputs = self.session.run(
                output_names=self.output_names,
                input_feed={self.input_name: images.numpy()},
            )
            # The graph names its outputs after the ObjectDetectionBatchOutput fields.
            return ObjectDetectionBatchOutput(
                **{
                    name: torch.from_numpy(value)
                    for name, value in zip(self.output_names, raw_outputs)
                }
            )
        self.session.run_with_iobinding(self.binding)
        return ObjectDetectionBatchOutput(**self.output_buffers)


class OpenVINOBackend(ObjectDetectionBackend):
    """Exports the model to OpenVINO and runs it on CPU."""

    def __init__(
        self,
        model: TaskModel,
        backend_args: OpenVINOBackendArgs,
        batch_size: int,
        out_dir: Path,
        device: torch.device,
        preprocessor: ObjectDetectionPreprocessor,
        postprocessor: ObjectDetectionPostprocessor,
        threshold: float = 0.0,
        sahi_config: ObjectDetectionSAHIConfig | None = None,
    ) -> None:
        if not isinstance(model, OpenVINOExportMixin):
            raise TypeError(f"{type(model).__name__} does not support OpenVINO export.")
        import openvino as ov

        # Keep the whole model on one device. super().__init__() moves the
        # postprocessor, a submodule of the model, to the CPU.
        model.to("cpu")
        export_kwargs = (
            dict(backend_args.export_args) if backend_args.export_args else {}
        )
        export_kwargs.setdefault("verify", False)
        export_kwargs["precision"] = backend_args.precision.export_precision()
        static_batch = not export_kwargs.get("dynamic_batch_size", True)
        if static_batch:
            export_kwargs["batch_size"] = batch_size
        model_path = out_dir / "model.xml"
        model.export_openvino(out=model_path, **export_kwargs)

        super().__init__(
            preprocessor=preprocessor,
            postprocessor=postprocessor,
            device=device,
            # The model input is fp32 for all export precisions.
            input_dtype=torch.float32,
            threshold=threshold,
            sahi_config=sahi_config,
        )
        if static_batch:
            self.static_batch_size = batch_size

        config = {}
        if backend_args.precision == ExportPrecision.F32_TRUE:
            # OpenVINO otherwise runs fp32 models in lower precision on some CPUs.
            config["INFERENCE_PRECISION_HINT"] = "f32"
        self.compiled_model = ov.Core().compile_model(model_path, "CPU", config)

    @property
    @override
    def stream(self) -> torch.cuda.Stream | None:
        return None

    @override
    def setup_forward(self, images: Tensor) -> None:
        pass

    @override
    def forward(self, images: Tensor) -> ObjectDetectionBatchOutput:
        outputs = self.compiled_model({"images": images.numpy()})
        return ObjectDetectionBatchOutput(
            logits=torch.from_numpy(outputs["logits"]),
            boxes=torch.from_numpy(outputs["boxes"]),
        )


class TensorRTBackend(ObjectDetectionBackend):
    """Builds a TensorRT engine from the model and runs it on a dedicated stream."""

    def __init__(
        self,
        model: TaskModel,
        backend_args: TensorRTBackendArgs,
        batch_size: int,
        out_dir: Path,
        device: torch.device,
        preprocessor: ObjectDetectionPreprocessor,
        postprocessor: ObjectDetectionPostprocessor,
        threshold: float = 0.0,
        sahi_config: ObjectDetectionSAHIConfig | None = None,
    ) -> None:
        import tensorrt as trt  # type: ignore[import-untyped,import-not-found]

        super().__init__(
            preprocessor=preprocessor,
            postprocessor=postprocessor,
            device=device,
            input_dtype=backend_args.precision.dtype(),
            threshold=threshold,
            sahi_config=sahi_config,
        )

        engine_path = out_dir / "model.engine"
        export_kwargs = (
            dict(backend_args.export_args) if backend_args.export_args else {}
        )
        export_kwargs.setdefault("max_batchsize", batch_size)
        export_kwargs.setdefault("opt_batchsize", batch_size)
        export_kwargs.setdefault("min_batchsize", 1)
        export_kwargs.setdefault("verbose", False)
        export_kwargs["precision"] = backend_args.precision.export_precision()
        # Disable verification by default to avoid numerical precision mismatches.
        export_kwargs.setdefault("verify", False)
        onnx_args = export_kwargs.pop("onnx_args", {})
        onnx_args.setdefault("verify", False)
        # A static ONNX batch size fixes all TensorRT profile batch sizes.
        if not onnx_args.get("dynamic_batch_size", True):
            onnx_args["batch_size"] = batch_size
            export_kwargs["min_batchsize"] = batch_size
            export_kwargs["opt_batchsize"] = batch_size
            export_kwargs["max_batchsize"] = batch_size
            self.static_batch_size = batch_size
        export_kwargs["onnx_args"] = onnx_args
        if not isinstance(model, TensorRTExportMixin):
            raise TypeError(f"{type(model).__name__} does not support TensorRT export.")
        model.to(device)
        model.export_tensorrt(out=engine_path, **export_kwargs)

        trt_logger = trt.Logger(trt.Logger.INFO)
        with open(engine_path, "rb") as f:
            runtime = trt.Runtime(trt_logger)
            self.engine = runtime.deserialize_cuda_engine(f.read())
        self.context = self.engine.create_execution_context()

        self.output_names: list[str] = []
        self.input_name = ""
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.input_name = name
            else:
                self.output_names.append(name)
        # The batch dimension may be dynamic (-1).
        self.input_shape = list(self.engine.get_tensor_shape(self.input_name))
        self.max_batchsize = int(
            self.engine.get_tensor_profile_shape(self.input_name, 0)[2][0]
        )

        # TensorRT adds synchronizations on the legacy default stream.
        self._stream = torch.cuda.Stream(device=self.device)  # type: ignore[no-untyped-call]
        # Filled by setup_forward.
        self.output_buffers: dict[str, Tensor] = {}
        self.trt = trt

    @property
    @override
    def stream(self) -> torch.cuda.Stream | None:
        return self._stream

    @override
    def setup_forward(self, images: Tensor) -> None:
        num_rows = images.shape[0]
        if not self.context.set_input_shape(
            self.input_name, [num_rows] + self.input_shape[1:]
        ):
            raise ValueError(
                f"The TensorRT engine accepts at most {self.max_batchsize} input rows, "
                f"but the batch has {num_rows}. With sahi_args, every image adds one "
                "row plus one row per tile. Increase export_args['max_batchsize']."
            )
        self.context.set_tensor_address(self.input_name, images.data_ptr())

        # Outputs are allocated here to keep the allocation out of the timed forward.
        self.output_buffers = {}
        for name in self.output_names:
            shape = list(self.context.get_tensor_shape(name))
            dtype = self.trt.nptype(self.engine.get_tensor_dtype(name))
            torch_dtype = torch.from_numpy(np.zeros(1, dtype=dtype)).dtype
            buffer = torch.empty(shape, dtype=torch_dtype, device=self.device)
            self.context.set_tensor_address(name, buffer.data_ptr())
            self.output_buffers[name] = buffer

    @override
    def forward(self, images: Tensor) -> ObjectDetectionBatchOutput:
        if not self.context.execute_async_v3(
            torch.cuda.current_stream(self.device).cuda_stream
        ):
            raise RuntimeError("TensorRT inference failed, see the TensorRT log.")
        # The engine names its outputs after the ObjectDetectionBatchOutput fields.
        return ObjectDetectionBatchOutput(**self.output_buffers)


# ONNX Runtime output type to torch dtype.
_ONNX_TO_TORCH_DTYPES: dict[str, torch.dtype] = {
    "tensor(float)": torch.float32,
    "tensor(float16)": torch.float16,
    "tensor(int64)": torch.int64,
    "tensor(int32)": torch.int32,
}


def _torch_to_numpy_dtype(dtype: torch.dtype) -> Any:
    return torch.empty(0, dtype=dtype).numpy().dtype.type


def _synchronize(device: torch.device) -> None:
    """Wait until all queued work on the device has finished."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()
