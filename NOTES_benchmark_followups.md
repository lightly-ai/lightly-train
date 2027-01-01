# Benchmark follow-ups

Temporary. Found while verifying #1027 on a GPU (RTX A6000, torch 2.8 cu128, TensorRT
10.16). Remove this file once each item has a ticket or a fix.

## LT-DETR fails with Torch `16-true` / `bf16-true`

- `benchmark_object_detection(backend_args={"format": "torch", "precision": "16-true"})`
  with LT-DETR: `RuntimeError: mat1 and mat2 must have the same dtype, but got Float and Half`.
- Cause: the Torch backend casts the whole model. The decoder runs the bbox refinement in
  fp32 (`rtdetrv2_decoder.py`, `output_fp32 = output.float()` with autocast disabled), so
  fp32 activations meet fp16 `bbox_head` weights.
- PicoDet works. fp16 ONNX/TensorRT work for LT-DETR: the export traces in fp32 and
  converts the graph afterwards.
- Options: raise a clear error for models with fp32 regions, or keep those modules in
  fp32 under `*-true`.

## TensorRT workspace is capped at 1 GB

- `tensorrt_helpers.py`: `config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)`.
- LT-DETR (`dinov3/vits16-ltdetr-coco`) with `max_batchsize=16` fails to build:
  `Skipping tactic 0 due to insufficient memory on requested size of 1160021248`, then
  `Could not find any implementation for node ...`.
- Limits the profile size for ViT backbones. This matters for SAHI, where every image
  adds one row plus one row per tile.
- Option: make the workspace configurable, or default to a fraction of the GPU memory.

## onnxruntime-gpu needs CUDA 13 from 1.32

- `onnxruntime-gpu==1.32.0` from PyPI loads `libcublasLt.so.13`. With torch cu12x the CUDA
  and TensorRT providers fail to load and the session falls back to CPU.
- `onnxruntime-gpu==1.23.2` works with torch cu128.
- The benchmark docs don't say how to install ONNX Runtime for the `cuda` / `tensorrt`
  providers. The error hint only mentions `LD_LIBRARY_PATH` for TensorRT.

## COCO checkpoints use different class names

- `dinov3/vits16-ltdetr-coco` uses VOC-style names (`aeroplane`, `motorbike`, `sofa`,
  `pottedplant`, `diningtable`, `tvmonitor`). `picodet-s-coco` uses COCO names
  (`airplane`, `motorcycle`, `couch`, ...).
- The benchmark matches dataset and model classes by name (#1005), so one data YAML can't
  be used for both models.

## Unaddressed findings from the #1027 code review

Not verified on a GPU.

- `TorchBackend` changes the caller's model in place (`to(device)`, `deploy()`, cast for
  `*-true`). A model object passed by the user is in half precision afterwards.
- `TensorRTBackend.setup_forward` reports every `set_input_shape()` failure as "Increase
  export_args['max_batchsize']", also when the batch is below a user-set
  `min_batchsize`.
- ONNX and TensorRT `setup_forward` rebind and reallocate output buffers for every batch,
  even if the shape doesn't change.
- `benchmark_task.py`: `collate_fn` is set on the DataLoader after
  `get_val_dataloader()` instead of passed via `loader_args`.
- `benchmark_task.py`: the `image.ndim == 2` branch in `_BenchmarkTransform.__call__` is
  unreachable, since the dataset always passes HWC images.
