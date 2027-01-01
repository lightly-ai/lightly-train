# Changelog

All notable changes to Lightly**Train** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and
this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.19.0](https://github.com/lightly-ai/lightly-train/compare/v0.18.2...v0.19.0) (2027-01-01)


### ⚠ BREAKING CHANGES

* apply color augmentations with the configured probability ([#1112](https://github.com/lightly-ai/lightly-train/issues/1112))
* **train:** add precision="auto" for fine-tuning and use it by default ([#1116](https://github.com/lightly-ai/lightly-train/issues/1116))
* **image-classification:** multi-GPU fine-tuning with DINOv2 backbones ([#1105](https://github.com/lightly-ai/lightly-train/issues/1105))
* **dinov3:** load checkpoints of SAT-493M ViT-L models ([#1104](https://github.com/lightly-ai/lightly-train/issues/1104))
* **ltdetr:** scale the jitter and mosaic sizes with the image size ([#1090](https://github.com/lightly-ai/lightly-train/issues/1090))
* **train:** reduce the automatic batch size when gradient_accumulation_steps is set ([#1085](https://github.com/lightly-ai/lightly-train/issues/1085))
* **ltdetr:** account for the number of devices in the automatic step schedule ([#1084](https://github.com/lightly-ai/lightly-train/issues/1084))
* **ltdetr:** raw outputs and OpenVINO and MIGraphX export for instance segmentation ([#1072](https://github.com/lightly-ai/lightly-train/issues/1072))
* **ltdetr:** typed predictions for instance segmentation ([#1071](https://github.com/lightly-ai/lightly-train/issues/1071))
* **benchmark:** benchmark SAHI inference ([#1027](https://github.com/lightly-ai/lightly-train/issues/1027))
* **picodet:** align PicoDet inference and export with LT-DETR ([#1026](https://github.com/lightly-ai/lightly-train/issues/1026))
* **object-detection:** typed predictions with row filtering ([#1025](https://github.com/lightly-ai/lightly-train/issues/1025))

### Added

* add ONNX, OpenVINO, TensorRT and MIGraphX export for image embedding models ([#1066](https://github.com/lightly-ai/lightly-train/issues/1066)) ([cbdbaf3](https://github.com/lightly-ai/lightly-train/commit/cbdbaf39a07527c574159a8732f170c48b47c743))
* **benchmark:** add OpenVINO backend ([#1057](https://github.com/lightly-ai/lightly-train/issues/1057)) ([86b0d2b](https://github.com/lightly-ai/lightly-train/commit/86b0d2b0ed8bdceb5ff8e298c827675240192d1b))
* **benchmark:** benchmark SAHI inference ([#1027](https://github.com/lightly-ai/lightly-train/issues/1027)) ([39e2ce6](https://github.com/lightly-ai/lightly-train/commit/39e2ce6700300900f3c1cb6f05d71003b069bf5b))
* **export:** support int8 OpenVINO export ([#1063](https://github.com/lightly-ai/lightly-train/issues/1063)) ([c479987](https://github.com/lightly-ai/lightly-train/commit/c479987e08588270c7ccea8635eb2600d87fb827))
* load pretrained checkpoints as image embedding models ([#1065](https://github.com/lightly-ai/lightly-train/issues/1065)) ([876c904](https://github.com/lightly-ai/lightly-train/commit/876c9045b4e0ae23c8b1552d9ee9953ff9148ef9))
* **ltdetr:** add keypoint detection training ([#1080](https://github.com/lightly-ai/lightly-train/issues/1080)) ([8af2765](https://github.com/lightly-ai/lightly-train/commit/8af27659aaa5851943b0e17f1ea53d0f7ccce9f3))
* **ltdetr:** add oriented object detection training ([#1097](https://github.com/lightly-ai/lightly-train/issues/1097)) ([b46ee7a](https://github.com/lightly-ai/lightly-train/commit/b46ee7a630df93b5eaa46690c9fe98b9aea72f65))
* **ltdetr:** raw outputs and OpenVINO and MIGraphX export for instance segmentation ([#1072](https://github.com/lightly-ai/lightly-train/issues/1072)) ([e65ee4f](https://github.com/lightly-ai/lightly-train/commit/e65ee4f19dfe8782178e35a5bc918ed730f804ae))
* **ltdetr:** show out-of-memory errors early by training the first steps at the largest image size ([#1099](https://github.com/lightly-ai/lightly-train/issues/1099)) ([a3dd06a](https://github.com/lightly-ai/lightly-train/commit/a3dd06a26a2b852c3a01ac88dc4a961081e77b6d))
* **ltdetr:** typed predictions for instance segmentation ([#1071](https://github.com/lightly-ai/lightly-train/issues/1071)) ([785e9a2](https://github.com/lightly-ai/lightly-train/commit/785e9a2e40081c06d4db20a19e20f09d11ca01d7))
* **object-detection:** add OpenVINO export ([#1056](https://github.com/lightly-ai/lightly-train/issues/1056)) ([a2cba3b](https://github.com/lightly-ai/lightly-train/commit/a2cba3bab41ecd40ff1ff42591483577f1695505))
* **object-detection:** typed predictions with row filtering ([#1025](https://github.com/lightly-ai/lightly-train/issues/1025)) ([f831d30](https://github.com/lightly-ai/lightly-train/commit/f831d309b9d283f1935b27f4717f8c7813a43887))
* **picodet:** align PicoDet inference and export with LT-DETR ([#1026](https://github.com/lightly-ai/lightly-train/issues/1026)) ([da1609c](https://github.com/lightly-ai/lightly-train/commit/da1609cbe5165593662a53b15defb335822ad0a1))
* **train:** add precision="auto" for fine-tuning and use it by default ([#1116](https://github.com/lightly-ai/lightly-train/issues/1116)) ([1963067](https://github.com/lightly-ai/lightly-train/commit/1963067a766a6275fb532993b408bb1fc08fcc5e))
* warn when resuming from a checkpoint of a different version ([#1087](https://github.com/lightly-ai/lightly-train/issues/1087)) ([883120e](https://github.com/lightly-ai/lightly-train/commit/883120ea89cf1d400e27864d760aa9c43bd76459))


### Fixed

* apply color augmentations with the configured probability ([#1112](https://github.com/lightly-ai/lightly-train/issues/1112)) ([8a7c9e4](https://github.com/lightly-ai/lightly-train/commit/8a7c9e4c9f141a1ba39876707e5e9889131bf3d8))
* avoid MPS autocast crash on torch&lt;2.5 ([#1050](https://github.com/lightly-ai/lightly-train/issues/1050)) ([1b1ed1d](https://github.com/lightly-ai/lightly-train/commit/1b1ed1dc9c271ef46eee7af2945a8a37ae2d2a17))
* **benchmark:** correct Torch backend timing, eval mode and fp16 device check ([#1022](https://github.com/lightly-ai/lightly-train/issues/1022)) ([d89b8c7](https://github.com/lightly-ai/lightly-train/commit/d89b8c77dcf445ab10cd8b4ada44a4814b3a0a28))
* **benchmark:** pad the partial last batch for static batch size exports ([#1053](https://github.com/lightly-ai/lightly-train/issues/1053)) ([4d8bcb5](https://github.com/lightly-ai/lightly-train/commit/4d8bcb535102f57cd16ebedc161bc4ad0f644bb0))
* correct the logged validation data time with gradient accumulation ([#1086](https://github.com/lightly-ai/lightly-train/issues/1086)) ([5e69ab6](https://github.com/lightly-ai/lightly-train/commit/5e69ab6e0241a8f0e58b607dd2f13123bd3df12c))
* **deps:** exclude albumentations versions that crash with scale jitter ([#1103](https://github.com/lightly-ai/lightly-train/issues/1103)) ([2734159](https://github.com/lightly-ai/lightly-train/commit/273415976f22f7ea65ec02c61eb1c3390d31f199))
* **dinov3:** don't change global torch.compile settings when creating a model ([#1100](https://github.com/lightly-ai/lightly-train/issues/1100)) ([a550038](https://github.com/lightly-ai/lightly-train/commit/a55003895133d68c4fd1def55ec022c37de2c9ce))
* **dinov3:** load checkpoints of SAT-493M ViT-L models ([#1104](https://github.com/lightly-ai/lightly-train/issues/1104)) ([786ba3c](https://github.com/lightly-ai/lightly-train/commit/786ba3c19f7e1c5ba6123c24fa6c194ff5fecf7d))
* **export:** raise a clear error for TensorRT 11 and share TensorRT export for object detection models ([#1051](https://github.com/lightly-ai/lightly-train/issues/1051)) ([41bad4e](https://github.com/lightly-ai/lightly-train/commit/41bad4e9bb853410bd7f3652beec754830b8f5f6))
* **image-classification:** multi-GPU fine-tuning with DINOv2 backbones ([#1105](https://github.com/lightly-ai/lightly-train/issues/1105)) ([f50d7be](https://github.com/lightly-ai/lightly-train/commit/f50d7be7df7460bd9423ea9087e35caaca63b027))
* **ltdetr:** account for the number of devices in the automatic step schedule ([#1084](https://github.com/lightly-ai/lightly-train/issues/1084)) ([d1c188b](https://github.com/lightly-ai/lightly-train/commit/d1c188b71830a3c8c7253e0293021d6d02b946b1))
* **ltdetr:** flip keypoints as pixel indices ([#1127](https://github.com/lightly-ai/lightly-train/issues/1127)) ([f9b65ce](https://github.com/lightly-ai/lightly-train/commit/f9b65ce7bf93774a79e1d3a8f8ff0a44c689b402))
* **ltdetr:** hide legacy edgecrafter/ names from the model list ([#1091](https://github.com/lightly-ai/lightly-train/issues/1091)) ([006765c](https://github.com/lightly-ai/lightly-train/commit/006765cc84b5c3ede9066f0ceb9e3407e2f08238))
* **ltdetr:** scale the jitter and mosaic sizes with the image size ([#1090](https://github.com/lightly-ai/lightly-train/issues/1090)) ([e77ffc6](https://github.com/lightly-ai/lightly-train/commit/e77ffc64af3ac9cb67094b87fe5669f083473e25))
* **ltdetr:** use precision="auto" by default for keypoint detection ([#1125](https://github.com/lightly-ai/lightly-train/issues/1125)) ([c3c8ef0](https://github.com/lightly-ai/lightly-train/commit/c3c8ef055cb8158c5c27116b8a69e5d3a45e4184))
* **ltdetr:** use the full learning rate when lr_warmup_steps is 0 ([#1119](https://github.com/lightly-ai/lightly-train/issues/1119)) ([d81e3fd](https://github.com/lightly-ai/lightly-train/commit/d81e3fda1e245934da9acfc0185c1f57c52b41ef))
* normalize 16-bit images correctly in embed, LT-DETR, and PicoDet ([#1120](https://github.com/lightly-ai/lightly-train/issues/1120)) ([7f8e464](https://github.com/lightly-ai/lightly-train/commit/7f8e46417cef0e21d251deb800ec4146c5cea993))
* reduce the automatic batch size when gradient_accumulation_steps is set ([75e7582](https://github.com/lightly-ai/lightly-train/commit/75e75822be4ae60bdf127e5e84b794f2b8b7229f))
* resize images only once with scale jitter for LT-DETR and PicoDet detection ([#1102](https://github.com/lightly-ai/lightly-train/issues/1102)) ([79a2a79](https://github.com/lightly-ai/lightly-train/commit/79a2a790ade9fd85a96096b35e3e20268e411fa3))
* resize object detection images on CPU for MPS with torch&lt;2.7 ([0c23b00](https://github.com/lightly-ai/lightly-train/commit/0c23b00d69b2270667dcd1a1ab4adb725563389c))
* **sahi:** pad small images instead of upscaling for object detection tiles ([#1049](https://github.com/lightly-ai/lightly-train/issues/1049)) ([0cabea4](https://github.com/lightly-ai/lightly-train/commit/0cabea4f1bb48c6716f458c6883e7edf3f2528db))
* **sahi:** use class-aware NMS for object detection tiles and share merge logic with instance segmentation ([#1024](https://github.com/lightly-ai/lightly-train/issues/1024)) ([d4de6ef](https://github.com/lightly-ai/lightly-train/commit/d4de6ef4f147ed9faa7ed9c8b9068f8ee368f668))
* support resizing object detection images on MPS with torch&lt;2.7 ([#1059](https://github.com/lightly-ai/lightly-train/issues/1059)) ([0c23b00](https://github.com/lightly-ai/lightly-train/commit/0c23b00d69b2270667dcd1a1ab4adb725563389c))
* sync batch norm statistics across GPUs in fine-tuning ([#1122](https://github.com/lightly-ai/lightly-train/issues/1122)) ([c00bfac](https://github.com/lightly-ai/lightly-train/commit/c00bfacc710421de3803e9623622376450c36489))
* **train:** reduce the automatic batch size when gradient_accumulation_steps is set ([#1085](https://github.com/lightly-ai/lightly-train/issues/1085)) ([75e7582](https://github.com/lightly-ai/lightly-train/commit/75e75822be4ae60bdf127e5e84b794f2b8b7229f))
* use different augmentations in every dataloader worker and epoch ([#1101](https://github.com/lightly-ai/lightly-train/issues/1101)) ([c0ac073](https://github.com/lightly-ai/lightly-train/commit/c0ac0739612c9496c53eb6b8ccc681adf1a45990))


### Changed

* **dinov2:** use the fast PyTorch attention to speed up models and save memory ([#1106](https://github.com/lightly-ai/lightly-train/issues/1106)) ([790d79f](https://github.com/lightly-ai/lightly-train/commit/790d79f81a34757ff08778bab7186b963ef5ac5f))
* **ltdetr:** merge the matches of the decoder layers faster ([#1108](https://github.com/lightly-ai/lightly-train/issues/1108)) ([12b7c5d](https://github.com/lightly-ai/lightly-train/commit/12b7c5d765ac160fd90cf456dca84db812bffbe6))
* **ltdetr:** reduce the memory needed by the attention layers ([#1107](https://github.com/lightly-ai/lightly-train/issues/1107)) ([7370841](https://github.com/lightly-ai/lightly-train/commit/73708414ee4cf87351889e08cc4caee72c5b268d))
* **ltdetr:** reduce the time and memory needed by the loss and matcher ([#1093](https://github.com/lightly-ai/lightly-train/issues/1093)) ([967f578](https://github.com/lightly-ai/lightly-train/commit/967f578b142b8b0619b72d204ff3eca718c64a9e))
* **picodet:** match targets in batches -- 2.72x faster on PicoDet-S ([#1043](https://github.com/lightly-ai/lightly-train/issues/1043)) ([98a9d71](https://github.com/lightly-ai/lightly-train/commit/98a9d71ff5776c38ff9a5bd480b330067b8151ff))
* **sahi:** merge instance segmentation tiles on GPU without per-mask loops ([#1047](https://github.com/lightly-ai/lightly-train/issues/1047)) ([d1c8158](https://github.com/lightly-ai/lightly-train/commit/d1c815887ef90961ea1f656710b64c83833bbf01))

## [0.18.2](https://github.com/lightly-ai/lightly-train/compare/v0.18.1...v0.18.2) (2026-12-14)


### Fixed

* **ltdetr:** keep a non-empty cosine phase in the auto schedule ([#1036](https://github.com/lightly-ai/lightly-train/issues/1036)) ([0ef337f](https://github.com/lightly-ai/lightly-train/commit/0ef337fea7c1cc2c7cc81c15a38940fb730c7ac2))
* **timm:** add arch name prefixes for emo, emo2 and tinynext models ([#1038](https://github.com/lightly-ai/lightly-train/issues/1038)) ([d3ddd5d](https://github.com/lightly-ai/lightly-train/commit/d3ddd5dc51043ab07f3859e1493f3806e69a36c8))

## [0.18.1](https://github.com/lightly-ai/lightly-train/compare/v0.18.0...v0.18.1) (2026-12-06)


### Fixed

* **benchmark:** match model and dataset classes by name ([#1005](https://github.com/lightly-ai/lightly-train/issues/1005)) ([1070e9f](https://github.com/lightly-ai/lightly-train/commit/1070e9f802862095a671d22f2a90269bc5e95763))
* **data:** refresh classification cache after CSV edits ([#989](https://github.com/lightly-ai/lightly-train/issues/989)) ([9588fad](https://github.com/lightly-ai/lightly-train/commit/9588fadbcf269f9b274e00074c72b22c71ed9c68))
* **deps:** declare pydantic as a direct dependency ([#1031](https://github.com/lightly-ai/lightly-train/issues/1031)) ([4448618](https://github.com/lightly-ai/lightly-train/commit/4448618d4690ec0dcd4123bfa9d3f755732fd7c1))
* **dicom:** load DICOM images with pydicom 2.x ([#1001](https://github.com/lightly-ai/lightly-train/issues/1001)) ([1d61179](https://github.com/lightly-ai/lightly-train/commit/1d61179bd4333c4428ce87d6fe47998049b2f9ba))
* **ltdetr:** compute train and val mAP with internal class ids ([#1004](https://github.com/lightly-ai/lightly-train/issues/1004)) ([61c5c4a](https://github.com/lightly-ai/lightly-train/commit/61c5c4a87e96b1ad038df933da0559a936a7e687))
* reinitialize detection heads when class counts differ ([#983](https://github.com/lightly-ai/lightly-train/issues/983)) ([a1c6c6c](https://github.com/lightly-ai/lightly-train/commit/a1c6c6c281d76dfca01c72bc8adf62333890f288))
* restore torch 2.1 support by importing Dim only where it is used ([#1000](https://github.com/lightly-ai/lightly-train/issues/1000)) ([5ef033f](https://github.com/lightly-ai/lightly-train/commit/5ef033f07e24bef8e0be01c8d3a573c35ec09747))
* **timm:** add arch name prefix for cspnext models ([#1013](https://github.com/lightly-ai/lightly-train/issues/1013)) ([73f6869](https://github.com/lightly-ai/lightly-train/commit/73f6869f303db4c0e91e92590d6d7d9b00668755))
* **timm:** add cspnext_ arch name prefix ([73f6869](https://github.com/lightly-ai/lightly-train/commit/73f6869f303db4c0e91e92590d6d7d9b00668755))


### Changed

* **eomt:** reduce instance validation mask memory ([#942](https://github.com/lightly-ai/lightly-train/issues/942)) ([b97cb7a](https://github.com/lightly-ai/lightly-train/commit/b97cb7ad8e68ea0bf5d30c38798e312464dddf23))

## [0.18.0] - 2026-10-24

### Added

- Add
  [C++ inference recipes](https://github.com/lightly-ai/lightly-train/tree/main/examples/cpp)
  for LT-DETR object detection with ONNX Runtime (CUDA execution provider) and TensorRT,
  both with zero-copy GPU input/output.
- Add export and inference examples for LT-DETR object detection with MIGraphX on AMD
  GPUs.
- Add multi-scale feature support to torchvision (ResNet, ConvNeXt, ShuffleNetV2) and
  ECViT backbones. The torchvision backbones are now available for linear semantic
  segmentation, for example with `model="torchvision/resnet50-linear"`.
- Add an optional `faster-coco-eval` backend that makes the object detection mAP
  computation during validation ~5x faster with identical results. Install it with
  `pip install "lightly-train[faster-coco-eval]"` and it is used automatically. Select
  the backend explicitly with `metric_args={"map": {"backend": ...}}`.
- Add `gradient_accumulation_steps` to `lightly_train.pretrain()`. Known limitation:
  with `gradient_accumulation_steps > 1`, the `dino` and `densecl` methods update their
  teacher/key encoder, center, and queues on every micro-batch instead of once per
  optimizer step.
- Add opt-in activation checkpointing for DINOv2, DINOv3, and ECViT backbones during
  pretraining with `activation_checkpoint_args={"enabled": True}`. Reduces peak GPU
  memory by ~30% on ViT-S/14.
- Make the aspect ratio range of the random resized crop configurable with `min_ratio`
  and `max_ratio`: `transform_args={"random_resize": {...}}` for pretraining and
  `transform_args={"random_crop": {...}}` for classification fine-tuning. The default
  stays `(3 / 4, 4 / 3)`.
- Restore the DINOv3.1 pretraining method.

### Changed

- Fine-tuning now requires `torchmetrics>=1.5` and fails with a clear error otherwise,
  for example when SuperGradients is installed. Object detection previously ran on older
  versions but reported mAP from an outdated implementation that does not match COCO
  eval.
- Pretraining now raises an error for `trainer_args={"accumulate_grad_batches": ...}`.
  Use `gradient_accumulation_steps` instead.
- The [licensing docs](https://docs.lightly.ai/train/stable/licensing.html) and the
  license notice stored in checkpoints and ONNX exports now state that AGPL-3.0 also
  covers trained model weights.

### Deprecated

### Removed

### Fixed

- Fix DINOv3 `-notpretrained` model names silently loading pretrained weights. Every
  DINOv3 backbone size now has a working `dinov3/<size>-notpretrained-ltdetr` and
  `dinov3/<size>-notpretrained-linear` model name. Also add
  `dinov2/vits14-noreg-notpretrained-ltdetr`.
- Fix `dinov3/<size>-eupe-ltdetr` model names loading non-EUPE weights.
- Fix `transform_args={"random_resize": None}` during pretraining still center cropping
  images that are not roughly square.
- Fix `data_time`, `batch_time` and `data_wait` metrics on CUDA.
- Support the timm model families added in timm 1.0.29 and 1.0.30 (`cpubone`,
  `lowformer`, `lcnetv2`, `deepseek_vit`, `qwen3_vit`, `iformer`, `efficientvim`).

### Security

## [0.17.0] - 2026-07-28

### Added

### Changed

- Raise the default mixup and mosaic probability from `0.5` to `0.75` for
  `ltdetrv2-s/m/l/x` object detection models. Other LTDETR models are unaffected.
- Lower the default `backbone_lr_factor` from `0.05` to `0.0025` for `ltdetrv2-m/l/x`
  object detection models. `ltdetrv2-s` and other LTDETR models are unaffected.

### Deprecated

### Removed

### Fixed

- Fix incorrect TensorRT inference for LT-DETR object detection and instance
  segmentation. TensorRT's optimizer/fusion pass around the `GridSample` ops used by
  deformable attention silently produced wrong activations, corrupting detections and
  masks, even with parser-compatible mode names. Deployment/export now replaces
  `grid_sample` with a gather-based bilinear equivalent that contains no `GridSample`
  op, so neither the parser mode-name issue nor the optimizer bug can apply; training
  keeps the faster fused `grid_sample`.

### Security

## [0.16.4] - 2026-07-24

### Added

- Add TIPSv2 vision backbones: `dinov2/vitb14-tipsv2`, `dinov2/vitl14-tipsv2`,
  `dinov2/vitso400m14-tipsv2`, and `dinov2/vitg14-tipsv2`.
- Add LTDETRv2 instance segmentation with `ltdetrv2-seg-s/m/l/x` models and
  COCO-pretrained checkpoints for fine-tuning or out-of-the-box inference.
- Add SAHI inference for LTDETRv2 instance segmentation through `model.predict_sahi()`.

### Changed

- Warn when a built-in distillation teacher is used with non-ImageNet input
  normalization, which can produce invalid teacher features.

### Deprecated

### Removed

- Remove the DINOv3.1 pretraining method.

### Fixed

- Preserve exponential-moving-average updates when resuming training, preventing a
  spurious validation-metric drop after the first resumed update.
- Skip degenerate predicted boxes during validation visualization and log a warning
  instead of crashing.
- Restore installation and package imports by using a released LightlySSL dependency.

### Security

## [0.16.3] - 2026-07-22

### Added

- Add support for [LingBot Vision](https://github.com/Robbyant/lingbot-vision) backbones
  `dinov3/vits16-lingbot`, `dinov3/vitb16-lingbot`, and `dinov3/vitl16-lingbot`.
- Add LingBot Vision backbones to the DINOv3 EoMT semantic, panoptic, and instance
  segmentation tasks: `dinov3/vits16-lingbot-eomt`, `dinov3/vitb16-lingbot-eomt`, and
  `dinov3/vitl16-lingbot-eomt`.
- Add tiny, tiny-plus, and small Depth Anything V3 depth estimation models — the
  smallest and fastest so far, distilled from ViT-L: `dinov3/dav3-relative-tiny`,
  `dinov3/dav3-relative-tiny-plus`, `dinov2/dav3-relative-small`,
  `dinov3/dav3-metric-tiny`, `dinov3/dav3-metric-tiny-plus`, and
  `dinov2/dav3-metric-small`.
- Add COCO-pretrained checkpoints for the `ltdetrv2-m` (`edgecrafter/ecvittplus-ltdetr`)
  and `ltdetrv2-l` (`edgecrafter/ecvits-ltdetr`) object detection models, available via
  the `ltdetrv2-m-coco` and `ltdetrv2-l-coco` aliases.

### Changed

- ONNX export for LT-DETR object detection now returns raw logits and normalized
  bounding boxes. Postprocessing is supposed to be applied outside the graph.

### Deprecated

### Removed

- Remove the DINOv3 EoMT semantic segmentation training `model_args.patch_size` option.
  The patch size is now determined by the selected model name; use a
  `dinov3/vit*32-eomt` model, such as `dinov3/vits32-eomt-coco`, to train with patch
  size 32.

### Fixed

- Fix ONNX export verification for task models: `Tensor.is_floating_point` was
  referenced without calling it, so the always-truthy bound method forced integer
  outputs (e.g. labels) through the float comparison path instead of the intended
  exact-match check.

### Security

## [0.16.2] - 2026-07-10

### Added

- Add `NaNCapture` for fine-tuning debugging: when a NaN/Inf is detected in parameter
  gradients during training, save a self-contained capture (model state dict +
  TrainModel class/init kwargs + the step's microbatches + RNG state) to
  `out_dir/debug/nan_capture/rank{R}/nan_capture.pt` and halt training. Replay via
  `lightly_train._debug.nan_capture.load_nan_capture(dir).replay()` to deterministically
  reproduce the failure in a notebook/REPL. Enable with
  `debug_args.nancapture.enabled=True`.
- Add ONNX and TensorRT export for depth estimation models via the `export_onnx` and
  `export_tensorrt` methods of `DepthAnythingDepthEstimation`.
- Add a `process_res_method` argument to depth estimation `predict`/`predict_batch`:
  `"square_resize"` (default), `"upper_bound_resize"`, or `"lower_bound_resize"`.
- Add a debugging tools tutorial that walks through gradient overflow detection with
  `underflow_overflow` and gradient norm logging, using the fine-tuning API and a
  deterministic synthetic dataset.

### Changed

- Consolidate the separate Depth Anything V2/V3 depth estimation task models into a
  single config-driven `DepthAnythingDepthEstimation` model.
- Depth estimation `predict`/`predict_batch` now default to `square_resize` (previously
  aspect-preserving upper/lower-bound per model), changing default depth outputs. Pass
  `process_res_method="upper_bound_resize"`/`"lower_bound_resize"` to restore the
  previous geometry.

### Deprecated

### Removed

- Removes the `DINOv3LTDETRObjectDetection` and `DINOv2LTDETRObjectDetection` classes in
  favor of the new `LTDETRObjectDetection` class. For the user, this changes nothing,
  since they don't use the class directly, but only its methods, which will remain
  available.

### Fixed

- Fixed an issue with legacy LT-DETR checkpoints that used a [0,1] normalization instead
  of the now-default ImageNet normalization.

### Security

## [0.16.1] - 2026-06-26

### Added

- Log the total gradient norm (`gradient_norm`) during finetuning. It is shown in the
  console as `grad_norm` and written to all configured loggers (JSONL, TensorBoard,
  Weights & Biases, MLflow). It is the pre-clipping norm when gradient clipping is
  enabled and the total gradient norm computed without clipping otherwise.

### Changed

### Deprecated

### Removed

### Fixed

- Fix checkpoint loading with `load_model` for legacy checkpoints of LT-DETR.

### Security

## [0.16.0] - 2026-06-25

### Added

- Add **LTDETRv2**, an improved object detection model that reaches 50.7
  mAP<sub>50:95</sub> on the COCO 2017 validation set (+1 mAP<sub>50:95</sub> over the
  previous LTDETR with a 55% shorter training schedule) and 5.4ms latency on an NVIDIA
  T4 (TensorRT, FP16, batch size 1, 640x640). Use the compact `ltdetrv2-s/m/l/x` models,
  which are built on [EdgeCrafter](https://arxiv.org/abs/2603.18739) ECViT backbones.
- Add depth estimation inference with Depth Anything V2 and V3 models, covering both
  relative and metric depth (`dinov2/dav2-relative-*`, `dinov2/dav2-metric-*`,
  `dinov2/dav3-relative-large`, `dinov2/dav3-metric-large`). Checkpoints are converted
  to the LightlyTrain format; the Apache-2.0 models are hosted for download, while the
  CC-BY-NC-4.0 Depth Anything V2 variants must be converted locally with
  `convert_checkpoint_dav2`.
- Add the `benchmark_object_detection` command (**beta**) to measure inference
  performance of an object detection model on a validation dataset. It reports detection
  accuracy (mAP/mAR, including per-class mAP) and timing statistics (latency and
  throughput), and writes a JSON result and a human-readable Markdown report. This is
  useful to compare inference backends and precisions before deployment. See the
  [benchmarking documentation](https://docs.lightly.ai/train/stable/object_detection.html#benchmarking)
  for details.
- Add Slicing Aided Hyper Inference (SAHI) for EoMT instance segmentation to improve
  small instance recall at inference via `model.predict_sahi()` method.

### Changed

- Update LTDETRv2 training defaults: the default `batch_size` is now `32` (was `16`),
  the default training schedule is `266_112` steps (6x ECDet-S, ~72 epochs at batch size
  32), `backbone_lr_factor` is now `0.05` (was `1e-2`), and `lr_warmup_steps` defaults
  to `"auto"` so short runs no longer warm up for longer than they train.

## [0.15.1] - 2026-05-28

### Added

- Add image logging for all fine-tuning tasks. Sample predictions are saved locally and
  forwarded to configured loggers (TensorBoard, Weights & Biases, MLflow).
- Add `predict_batch` for batched inference across all fine-tuning tasks.
- Configurable `patch_size` for DINOv3 LT-DETR models.
- Added decoder and losses from [D-FINE](https://github.com/Peterande/D-FINE).
- Add support for choosing LR scheduler for LTDETR object detection. You can specify the
  scheduler with `model_args.scheduler_name`, choosing either `linear` or `flat-cosine`.
- ONNX export for models that support dynamic batch sizes can now specify if the batch
  size should be dynamic with the `dynamic_batch_size` keyword argument.
- Explicit support for all YOLO26 variants.

### Changed

### Deprecated

### Removed

### Fixed

- Fix ONNX export for DINOv3 EoMT panoptic, semantic, and instance segmentation models
  by switching to dynamo-based export. Requires torch >= 2.5.0.
- Fix PicoDet fine-tuning with mismatched `num_classes`.
- Fix DINOv3 LT-DETR patch size precedence so `model_args.patch_size` overrides the
  backbone default.
- Fix TensorRT export with LT-DETR ViT-S, which caused overflows due to non-enforcement
  of "strongly-typed" option in the TensorRT exporter.

### Security

## [0.15.0] - 2026-04-16

**New Distillation Method and Custom Teacher Models:** We release the new
[Distillationv3](https://docs.lightly.ai/train/stable/pretrain_distill/methods/distillation.html)
method that achieves better generalization across fine-tuning tasks and works better
with DINOv3 teacher models. The new method also supports using
[custom teacher models](https://docs.lightly.ai/train/stable/pretrain_distill/methods/distillation.html#methods-distillation-custom-models)

### Added

- Add distillationv3 method for dense as well as global feature distillation.
- Add support for custom teacher models with distillationv3.
- Add support for the new
  [EUPE models from Meta](https://github.com/facebookresearch/EUPE) for all
  distillation, pretraining, and fine-tuning tasks. For example, use
  `dinov3/vits16-eupe` instead of `dinov3/vits16` to load the EUPE pretrained ViT-S/16
  model. See the
  [documentation](https://docs.lightly.ai/train/stable/pretrain_distill/models/dinov3.html#supported-models)
  for all supported models.
- Add `Mosaic` augmentation for LTDETR object detection training.
- Add `CopyBlend` augmentation for LTDETR object detection training.
- Add `MixUp` augmentation for LTDETR object detection training.
- Add logging of completed `epoch`s to the console and the loggers.
- Add support for COCO object detection dataset format.
- Add support for COCO instance segmentation dataset format.
- Semantic segmentation now allows one to specify classes from a JSON file.

### Changed

- Default distillation method is now v3 (previously v2), with a DINOv3 teacher instead
  of a DINOv2 teacher. Previous default still available with `method="distillationv2"`.
- Make `ScaleJitter` in LTDETR step-aware. Now you can stop the augmentation by adding a
  `step_stop` args like the following
  `transform_args={"scale_jitter": {"step_stop": 10000}}`

### Deprecated

### Removed

- Remove `StopPolicy` and use `ActivationPolicy` instead for more fine-grained control
  over the step-aware augmentations.

### Fixed

### Security

## [0.14.3] - 2026-03-26

### Added

- Add support for DINOv2
  [panoptic segmentation](https://docs.lightly.ai/train/stable/panoptic_segmentation.html)
  inference and fine-tuning.
- Add support for `metric_args` in all fine-tuning commands to allow configuring the
  metrics used for validation and best model checkpointing. See the
  [documentation](https://docs.lightly.ai/train/stable/settings/train_settings.html#metric-args)
  for details.
- Add option to freeze the backbone for all EoMT models during training with the
  `model_args={"backbone_freeze": True}` argument.
- Add `YOLOOrientedObjectDetectionDataset` for loading YOLO oriented object detection
  datasets with (cx, cy, w, h, angle) bounding boxes.

### Changed

- PicoDet switched to O2O NMS-free inference/export, updated L preset to
  `picodet/l-640`, and improved ONNX/TensorRT export robustness.

### Removed

- It is no longer possible to set `seed=None`. Instead, an integer seed must be provided
  for reproducibility. This fixes a bug where recent PyTorch Lightning versions (>=2.2)
  no longer generate random seeds when `seed=None` is set.
- LTDETR no longer supports the `detector_weight_decay` and `backbone_weight_decay`
  arguments. Instead use the general `weight_decay` argument.

### Fixed

- Fix incorrect model name format in `export_model()` log example for DINOv2 and DINOv3
  packages. The example now shows the correct format (without prefix) that works with
  `get_model()`.
- Fix the wrong config of ScaleJitter sizes of LT-DETR.
- Fix a bug when loading DINOv3 LTDETR checkpoints that were not pretrained on COCO
  which resulted in backbone weights not being loaded.

### Security

## [0.14.2] - 2026-02-24

**New Classification Support:** You can now train image classification models with
LightlyTrain! See the
[classification documentation](https://docs.lightly.ai/train/stable/image_classification.html)
for more information.

### Added

- Add
  [classification support](https://docs.lightly.ai/train/stable/image_classification.html)
- Add support for frozen backbone training in LTDETR and Picodet object detection
  models. Set `model_args={"backbone_freeze": True}` in `train_object_detection` to
  freeze the backbone and reduce VRAM usage.
- Add LTDETR support for DINOv3 ViT-B/L and DINOv2 ViT-L/B/G models. Pretrained weights
  are not yet available for these models.
- Add support for fine-tuning DINOv2 models for instance segmentation with the
  `train_instance_segmentation` command. See the
  [instance segmentation documentation](https://docs.lightly.ai/train/stable/instance_segmentation/eomt.html#instance-segmentation-eomt-model)
  for more information.

### Fixed

- Filter invalid bounding boxes in instance segmentation
- Fix incorrect logging of training times.

## [0.14.1] - 2026-02-09

### Added

- Add Python 3.13 support.
- Add random rotation transforms for all fine-tuning tasks.
- Add DistillationV3 preview tailored for ViT models.
- Skip weight decay for bias/norm/token/etc. layers.
- Add automatic fine-tuning learning rate scaling based on batch size for all tasks.
- Log fine-tuning training time breakdown.

### Changed

- Missing object detection and instance segmentation label files are now treated as
  images without objects instead of being skipped. This can be configured by setting the
  `skip_if_label_file_missing` flag in the `data` argument of the
  `train_object_detection` and `train_instance_segmentation` functions respectively.
- DINO now updates the teacher temperature and last layer freezing based on the number
  of training steps instead of epochs.

### Fixed

- Fix missing libxcb1 dependency in Dockerfile causing cv2 import errors.
- Fix issue when fine-tuning panoptic segmentation models with a different number of
  classes than the pretrained model.

## [0.14.0] - 2026-01-19

**New PicoDet Models:** We release a preview of PicoDet object detection models for
[low-power embedded devices](https://docs.lightly.ai/train/stable/object_detection.html#benchmark-results)!

**New Tiny Models:** We release tiny DINOv3 based models for
[instance segmentation](https://docs.lightly.ai/train/stable/instance_segmentation/eomt.html#instance-segmentation-eomt-benchmark-results),
[panoptic segmentation](https://docs.lightly.ai/train/stable/panoptic_segmentation.html#benchmark-results),
and
[semantic segmentation](https://docs.lightly.ai/train/stable/semantic_segmentation.html#benchmark-results)!

**New ONNX and TensorRT FP16 Export:** You can now export all supported models to ONNX
and TensorRT in FP16 precision for faster inference!
[Object detection](https://docs.lightly.ai/train/stable/object_detection.html#exporting-a-checkpoint-to-onnx),
[instance segmentation](https://docs.lightly.ai/train/stable/instance_segmentation/eomt.html#instance-segmentation-eomt-onnx),
[panoptic segmentation](https://docs.lightly.ai/train/stable/panoptic_segmentation.html#exporting-a-checkpoint-to-onnx),
and
[semantic segmentation](https://docs.lightly.ai/train/stable/semantic_segmentation.html#exporting-a-checkpoint-to-onnx)
are supported!

### Added

- Add PicoDet family of object detection models for low-power embedded devices.
- Add tiny semantic segmentation models.
- Add tiny instance segmentation models.
- Add tiny panoptic segmentation models.
- Add FP16/FP32 ONNX and TensorRT export for object detection models.
- Add FP16/FP32 ONNX and TensorRT export for instance segmentation models.
- Add FP16/FP32 ONNX and TensorRT export for panoptic segmentation models.
- Add FP16/FP32 ONNX and TensorRT export for semantic segmentation models.
- Add example jupyter notebooks for ONNX and TensorRT export.
- Add Slicing Aided Hyper Inference (SAHI) for object detection to improve small objects
  recall at inference.
- Add pretraining support for Ultralytics RT-DETR models.
- Add support for different patch size in EoMT and semantic segmentation.
- Add classwise metrics support for object detection models.
- Add ignore_classes support for object detection models.

### Changed

- Change default DINOv3 EoMT semantic segmentation image size from 518x518 to 512x512.
- New checkpoints for the COCO pretrained DINOv3 EoMT semantic segmentation models.

### Fixed

- Fix numerical stability issues in LTDETR's matcher.
- Fix issue when resuming from interrupted runs with custom model args.

### Security

## [0.13.2] - 2025-12-29

### Added

- Support for pretraining RF-DETR 1.3 models.

### Changed

- Export only EMA weights for object detection models. This reduces the exported model
  size by 2x.

### Fixed

- Fix pretrained ViT-small panoptic segmentation model checkpoint.

## [0.13.1] - 2025-12-18

### Fixed

- Fix bug in ONNX export for object detection models.

## [0.13.0] - 2025-12-15

**New DINOv3 Tiny Object Detection Models:** We release tiny DINOv3 models pretrained on
COCO for
[object detection](https://docs.lightly.ai/train/stable/object_detection.html#coco)!

**New DINOv3 Panoptic Segmentation:** You can now run inference and fine-tune DINOv3
models for
[panoptic segmentation](https://docs.lightly.ai/train/stable/panoptic_segmentation.html)!

### Added

- New COCO pretrained
  [tiny LTDETR](https://docs.lightly.ai/train/stable/object_detection.html#coco) models
  `vitt16` and `vitt16plus`.
- Support for DINOv3
  [panoptic segmentation](https://docs.lightly.ai/train/stable/panoptic_segmentation.html)
  inference and fine-tuning.
- Quick start guide for
  [object detection](https://colab.research.google.com/github/lightly-ai/lightly-train/blob/main/examples/notebooks/object_detection.ipynb).
- Possibility to load backbone weights in LTDETR.
- [ONNX export](https://docs.lightly.ai/train/stable/object_detection.html#exporting-a-checkpoint-to-onnx)
  for LTDETR.
- Add
  [Weights & Biases logging support](https://docs.lightly.ai/train/stable/object_detection.html#weights-biases)
  for all fine-tuning tasks.
- Log best validation metrics at the end of training.

### Changed

- Rename `lightly_train.train()` to `lightly_train.pretrain()`. The old name is still
  available as an alias for backward compatibility but will be removed in a future
  release.
- Restructured the documentation to better reflect the different workflows supported by
  LightlyTrain.

### Fixed

- Fix bug in `model.predict()` for object detection models.
- Fix bug in object detection transforms when using images with dtype float32.
- Fix bug when running pretraining on an MPS device.
- Fix bug when resuming training with a recent PyTorch version.
- Fix bug when resuming a crashed run that was initialized from a pretrained COCO model.

## [0.12.4] - 2025-11-26

### Fixed

- Fix bug in `model.predict()` for object detection models.

## [0.12.3] - 2025-11-26

### Added

- Add support for specifying data configs in YAML format.

### Changed

- Improve the layout of the object detection training logs.

### Deprecated

- Deprecate `reuse_class_head` argument in the `train`/`pretrain` command. The model
  will now automatically reuse the classification head only when the number of classes
  in the data config matches that in the checkpoint. Otherwise, the classification head
  will be re-initialized.

### Fixed

- Fix `image_size` not tuple when training from pretrained model.
- Fix a bug when fine-tuning a model with `resume_interrupted=True`.
- Fix `num_classes` not updated when loading an object detection checkpoint with
  different number of classes.

## [0.12.2] - 2025-11-14

### Fixed

- Fix `image_size` not tuple when training from pretrained model.

## [0.12.1] - 2025-11-13

### Added

- Add support for DINOv3
  [instance segmentation](https://docs.lightly.ai/train/stable/instance_segmentation/index.html)
  inference and fine-tuning.
- Add support for loading
  [DICOM images](https://docs.lightly.ai/train/stable/data/dicom.html) as input data for
  training and inference.
- Add event tracking, disable with `LIGHTLY_TRAIN_EVENTS_DISABLED=1`
- Add support for fine-tuning object detection models with custom image resolutions.

## [0.12.0] - 2025-11-06

💡 **New DINOv3 Object Detection:** Run inference or fine-tune DINOv3 models for
[object detection](https://docs.lightly.ai/train/stable/object_detection.html)! 💡

### Added

- Add support for
  [DINOv3 object detection](https://docs.lightly.ai/train/stable/object_detection.html)
  model training.
- Add
  [semantic segmentation autolabeling](https://docs.lightly.ai/train/stable/predict_autolabel.html)
  support with `predict_semantic_segmentation`.
- Add support for DINOv3 ConvNeXt models.
- Automatically download DINOv3 weights.
- Add support for passing pretrained model names or checkpoint paths as `model` argument
  to the model training functions like `train_semantic_segmentation`.

### Changed

- Widen PyTorch constraint — remove `<2.6` upper bound to allow PyTorch 2.6 and later
  that is officially supported by PyTorch Lightning 2.5.
- Rename `load_model_from_checkpoint` to `load_model`. The function now downloads
  checkpoints that do not exist locally.

### Fixed

- Fix issue with loading DINOv3 SAT493m checkpoints.
- Fixed an issue where dataset cache files were incorrectly saved.

## [0.11.4] - 2025-10-08

### Added

- Add support for saving the best semantic segmentation checkpoints and model weights
  during training.
- Expose more arguments for the checkpointing callback in pretraining.
- Add LT-DETR inference support with DINOv2 and DINOv3 ConvNext backbones.

### Changed

- Change default precision to `bf16-mixed` for pretraining on GPUs that support it.

### Fixed

- Fix warning about too few epochs for DINOv2 which occurs with the default epoch
  calculation.
- Fix PyTorch bus errors caused by memory-map file write conflicts when launching
  multiple runs with `.train_semantic_segmentation()`.

## [0.11.3] - 2025-09-25

### Added

- Add EoMT semantic segmentation benchmark results and model weights trained on ADE20k,
  COCO-Stuff, and Cityscapes datasets.
- Add support for exporting the semantic segmentation model weights to
  `exported_models/exported_last.pt`.
- Add support for allow loading semantic segmentation model weights for training.
- Add `simplify` flag to ONNX `export_task`.
- Add support for using DINOv3 models as teacher in distillationv1.

### Fixed

- Fix a bug in `model.predict()` with `ignore_index`.
- Speed up listing of filenames in large datasets.

## [0.11.2] - 2025-09-08

### Added

- Add support for using multi-channel masks for the inputs in semantic segmentation.
- Add support for training models on multi-channel images with
  `transform_args={"num_channels": 4}`.
- Add support for using custom mask names for the inputs in semantic segmentation.
- Add `precision` flag to ONNX export task to specify if we export with float16 or
  float32 precision.

### Fixed

- Fix issue where segmentation fine-tuning could fail when encountering masks containing
  only unknown classes.
- Fix issue with mmap cache when multiple runs use the same dataset on the same machine.
- Speed up logging of datasets with many files.

## [0.11.1] - 2025-08-28

### Added

- Add support for DINOv2 linear semantic segmentation models. You can train them with
  `model="dinov2/vits14-linear"` in the `train_semantic_segmentation` command. Those
  models are trained with a linear head on top of a frozen backbone and are useful to
  evaluate the quality of pretrained DINOv2 models.
- Make fine-tune transform arguments configurable in the `train_semantic_segmentation`
  command. You can now use the `transform_args` argument like this
  ```python
  transform_args={
    "image_size": (448, 448), # (height, width)
    "normalize": {"mean": (0.0, 0.0, 0.0), "std": (0.5, 0.5, 0.5)}, # (r, g, b) channels
  }
  ```
  to customize the image augmentations used during training and validation. See the
  [semantic segmentation documentation](https://docs.lightly.ai/train/stable/semantic_segmentation.html#default-image-transform-arguments)
  for more information.
- Add support for the channel drop transform in the `train_semantic_segmentation`
  command.
- Add support for mapping multiple classes into a single class for semantic segmentation
  datasets. You can now use a dictionary in the `classes` entry of the `data` argument
  in the `train_semantic_segmentation` command like this:
  ```python
  data={
    "classes": {
      0: {"name": "background", "values": [0, 255]}, # Map classes 0 and 255 to class 0
      1: {"name": "class 1", "values": [1]},
      2: "class 2",  # Still supported. Equivalent to {"name": "class 2", "values": [2]}
    },
  }
  ```

### Fixed

- Models loaded with `load_model_from_checkpoint` are now automatically moved to the
  correct device.
- Loading EoMT models with `load_model_from_checkpoint` no longer raises a missing key
  error.
- Fix MLFlow logging on AzureML.

## [0.11.0] - 2025-08-15

🚀 **New DINOv3 Support:** Pretrain your own model with
[distillation](https://docs.lightly.ai/train/stable/pretrain_distill/methods/distillation.html#methods-distillation)
from DINOv3 weights. Or fine-tune our SOTA
[EoMT semantic segmentation model](https://docs.lightly.ai/train/stable/semantic_segmentation.html#semantic-segmentation-eomt-dinov3)
with a DINOv3 backbone! 🚀

### Added

- Distillation now supports
  [DINOv3 pretrained weights](https://docs.lightly.ai/train/stable/pretrain_distill/methods/distillation.html#methods-distillation)
  as teacher.
- Semantic Segmentation now supports
  [DINOv3 pretrained weights](https://docs.lightly.ai/train/stable/semantic_segmentation.html#semantic-segmentation-eomt-dinov3)
  as EoMT backbone.

### Changed

- LightlyTrain now infers the best number of epochs based on the chosen method, dataset
  size and batch size.

## [0.10.0] - 2025-08-04

🔥 **New: Train state-of-the-art semantic segmentation models** with our new
[**DINOv2 semantic segmentation**](https://docs.lightly.ai/train/stable/semantic_segmentation.html)
fine-tuning method! 🔥

### Added

- DINOv2 semantic segmentation fine-tuning with the `train_semantic_segmentation`
  command. See the
  [semantic segmentation documentation](https://docs.lightly.ai/train/stable/semantic_segmentation.html)
  for more information.
- Support for image resolutions that are not a multiple of the patch size in DINOv2.

### Changed

- DINOv2 model names to be more consistent with the new naming scheme. The model name
  scheme changed from `dinov2_vit/vits14_pretrain` to `dinov2/vits14`. The pretrained
  weights are now always loaded by default, making the `pretrain` suffix redundant.
- DINOv2 models are now using registers by default which increases model performance.
  You can continue using models without registers with the `-noreg` suffix:
  `dinov2/vits14-noreg`.
- DINOv2 and distillation to work with image resolutions that are not a multiple of the
  patch size.
- Temporary files are now stored in the `~/.cache/lightly-train` directory be default.
  The location can be changed with the `LIGHTLY_TRAIN_CACHE_DIR` environment variable.

### Deprecated

- The `dinov2_vit/vits14_pretrain` model name is deprecated and will be removed in a
  future release. Use `dinov2/vits14` instead.

## [0.9.0] - 2025-07-21

### Added

- Add an extra `teacher_weights` argument in `method_args` to allow loading pretrained
  DINOv2 teacher weights for distillation methods.
- Add support for allowing images with different number of channels in the channel drop
  transform.
- Add documentation for the
  [RT-DETRv2 models](https://docs.lightly.ai/train/stable/pretrain_distill/models/rtdetr.html).
- Add warning for situations where the number of steps is below the recommendation for
  DINOv2.

### Changed

- The callback `DeviceStatsMonitor` is now disabled by default.
- Replace epoch-based warmup hyperparameters with iteration-based ones.

### Removed

- Remove a note and specific recommendation for using DINOv2 with pretrained weights in
  the documentation.

## [0.8.1] - 2025-06-23

### Added

- Add `student_freeze_backbone_epochs` option to DINOv2 method to control how many
  epochs the student backbone is frozen during training. We suggest setting it to 1 when
  starting from DINOv2 pretrained weights. See the
  [DINOv2 documentation](https://docs.lightly.ai/train/stable/pretrain_distill/methods/dinov2.html)
  for more information.
- Add channel drop transform.
- Add option to load multi-channel images with `LIGHTLY_TRAIN_IMAGE_MODE="UNCHANGED"`.
- Add option to reuse memmap dataset file via environment variable:
  `LIGHTLY_TRAIN_MMAP_REUSE_FILE=True`.

## [0.8.0] - 2025-06-10

### Added

- **DINOv2 pretraining is now available** with the `method="dinov2"` argument. The
  method is in beta and further improvements will be released in the coming weeks. See
  the
  [DINOv2 documentation](https://docs.lightly.ai/train/stable/pretrain_distill/methods/dinov2.html)
  for more information.
- Support for
  [Torchvision ShuffleNetV2 models](https://docs.lightly.ai/train/stable/pretrain_distill/models/torchvision.html).
- [RT-DETR](https://docs.lightly.ai/train/stable/pretrain_distill/models/rtdetr.html)
  has now an integrated model wrapper.

### Changed

- The
  [Ultralytics YOLO tutorial](https://docs.lightly.ai/train/stable/tutorials/yolo/index.html)
  now highlights better how to use YOLO with LightlyTrain.

### Deprecated

- The `resume` parameter in the `train` command is deprecated in favor of
  `resume_interrupted` and will be removed in a future release. The new parameter
  behaves the same as the old one but is more explicit about its purpose. See
  [the documentation](https://docs.lightly.ai/train/stable/pretrain_distill/index.html#resume-training)
  for more information.

## [0.7.0] - 2025-05-26

### Added

- Add **Distillation v2** method that achieves higher accuracy and trains up to 3x
  faster than Distillation v1. The new method is selected as default by LightlyTrain
  with `method="distillation"`.
- Add MLflow logger to enable system and model metric logging.
- Add support for lists of files and folders as input to the `embed` and `train`
  commands.
- Add faster dataset initialization (SLURM and Windows).
- Add configurable periodic model export.
- Add training precision option `float32_matmul_precision`.
- Add tutorial:
  [Train embedding models with LightlyTrain](https://docs.lightly.ai/train/stable/tutorials/embedding/index.html).

### Changed

- Distillation v1 is now selected with `method="distillationv1"`.
- All commands (`embed`, `export`, and `train`) now require keyword arguments as input.
- [Custom models](https://docs.lightly.ai/train/stable/pretrain_distill/models/custom_models.html)
  now require the `get_model` method to be implemented.
- Distillation methods now use the teacher model from the
  [official DINOv2 implementation](https://github.com/facebookresearch/dinov2).
- The RT-DETR example uses RT-DETRv2, imposing fewer constraints on package versions.

### Removed

- Dependency on the transformers library.

### Fixed

- `num_workers="auto"` now limits the number of workers to a maximum of 8 workers/GPU to
  avoid overloading systems with many CPU cores.

## [0.6.3] - 2025-04-23

### Added

- Transforms and methods are now documented on dedicated pages.
- Add
  [version compatibility table](https://docs.lightly.ai/train/stable/installation.html#version-compatibility)
  to the documentation.

### Fixed

- Fix image size mismatch issue when using TIMM models and DINO.

## [0.6.2] - 2025-04-09

### Added

- Document
  [RF-DETR models](https://docs.lightly.ai/train/stable/pretrain_distill/models/rtdetr.html).
- Add [frequently asked questions](https://docs.lightly.ai/train/stable/faq.html) page.
- Add
  [Torchvision classification tutorial](https://docs.lightly.ai/train/stable/tutorials/resnet/index.html).
- Add
  [depth estimation tutorial](https://docs.lightly.ai/train/stable/tutorials/depth_estimation/index.html).

### Changed

- Increase minimum Wandb version to `0.17.2` which contains fixes for `numpy>=2.0`
  support.
- Limit PyTorch version to `<2.6`. We'll remove this limitation once PyTorch Lightning
  2.6 is released.
- Limit Python version to `<3.13`. We'll remove this limitation once PyTorch supports
  Python 3.13.

### Removed

- Remove Albumentations versions `1.4.18-1.4.22` support.

## [0.6.1] - 2025-03-31

### Added

- Add support for RFDETR models.
- Document platform compatibility.

### Changed

- TensorBoard is now automatically installed and no longer an optional dependency.
- Update the
  [Models documentation](https://docs.lightly.ai/train/stable/pretrain_distill/models/index.html).
- Update the
  [YOLO tutorial](https://docs.lightly.ai/train/stable/tutorials/yolo/index.html)

### Removed

- Remove DenseCL from the documentation.

## [0.6.0] - 2025-03-24

### Added

- Add support for DINOv2 distillation pretraining with the `"distillation"` method.
- Add support for
  [YOLO11 and YOLO12 models](https://docs.lightly.ai/train/stable/pretrain_distill/models/ultralytics.html).
- Add support for
  [RT-DETR models](https://docs.lightly.ai/train/stable/pretrain_distill/models/rtdetr.html).
- Add support for
  [YOLOv12 models](https://docs.lightly.ai/train/stable/pretrain_distill/models/yolov12.html)
  by the original authors.
- The Git info (branch name, commit, uncommited changes) for the LightlyTrain package
  and the directory from where the code runs are now logged in the `train.log` file.

### Changed

- The default pretraining method is now `"distillation"`.
- The default embedding format is now `"torch"`.
- The log messages in the `train.log` file are now more concise.

### Fixed

- Ensures proper usage of the `blur_limit` parameter in the `GaussianBlur` transforms.

## [0.5.0] - 2025-03-04

### Added

- Add tutorial on how to use
  [LightlyTrain with YOLO](https://docs.lightly.ai/train/stable/tutorials/yolo/index.html).
- Show the
  [`data_wait` percentage](https://docs.lightly.ai/train/stable/performance/index.html#finding-the-performance-bottleneck)
  in the progress bar to better monitor performance bottlenecks.
- Add
  [auto format](https://docs.lightly.ai/train/stable/pretrain_distill/export.html#format)
  export with example logging, which automatically determines the best export option for
  your model based on the
  [used model library](https://docs.lightly.ai/train/stable/pretrain_distill/models/index.html#supported-libraries).
- Add support for configuring the random rotation transform via
  `transform_args.random_rotation`.
- Add support for configuring the color jitter transform via
  `transform_args.color_jitter`.
- When using the DINO method and configuring the transforms: Removes `local_view_size`,
  `local_view_resize` and `n_local_views` from `DINOTransformArgs` in favor of
  `local_view.view_size`, `local_view.random_resize` and `local_view.num_views`. When
  using the CLI, replace `transform_args.local_view_size` with
  `transform_args.local_view.view_size`, ... respectively.
- Allow specifying the precision when using the `embed` command. The loaded checkpoint
  will be casted to that precision if necessary.

### Changed

- Increase default DenseCL SGD learning rate to 0.1.
- Dataset initialization is now faster when using multiple GPUs.
- Models are now automatically exported at the end of a training.
- Update the docker image to PyTorch 2.5.1, CUDA 11.8, and cuDNN 9.
- Switched from using PIL+torchvision to albumentations for the image transformations.
  This gives a performance boost and allows for more advanced augmentations.
- The metrics `batch_time` and `data_time` are grouped under `profiling` in the logs.

### Fixed

- Fix Ultralytics model export for Ultralytics v8.1 and v8.2
- Fix that the export command may fail when called in the same script as a train command
  using DDP.
- Fix the logging of the `train_loss` to report the batch_size correctly.

## [0.4.0] - 2024-12-05

### Added

- Log system information during training
- Add
  [Performance Tuning guide](https://docs.lightly.ai/train/stable/performance/index.html)
  with documentation for
  [multi-GPU](https://docs.lightly.ai/train/stable/performance/multi_gpu.html) and
  [multi-node](https://docs.lightly.ai/train/stable/performance/multi_node.html)
  training
- Add
  [Pillow-SIMD support](https://docs.lightly.ai/train/stable/performance/index.html#dataloader-bottleneck-cpu-bound)
  for faster data processing
  - The docker image now has Pillow-SIMD installed by default
- Add
  [`ultralytics`](https://docs.lightly.ai/train/stable/pretrain_distill/export.html#format)
  export format
- Add support for DINO weight decay schedule
- Add support for SGD optimizer with `optim="sgd"`
- Report final `accelerator`, `num_devices`, and `strategy` in the resolved config
- Add [Changelog](https://docs.lightly.ai/train/stable/changelog.html) to the
  documentation

### Changed

- Various improvements for the DenseCL method
  - Increase default memory bank size
  - Update local loss calculation
- Custom models have a
  [new interface](https://docs.lightly.ai/train/stable/pretrain_distill/models/custom_models.html#custom-models)
- The number of warmup epochs is now set to 10% of the training epochs for runs with
  less than 100 epochs
- Update default optimizer settings
  - SGD is now the default optimizer
  - Improve default learning rate and weight decay values
- Improve automatic `num_workers` calculation
- The SPPF layer of Ultralytics YOLO models is no longer trained

### Removed

- Remove DenseCLDINO method
- Remove DINO `teacher_freeze_last_layer_epochs` argument

## [0.3.2] - 2024-11-06

### Added

- Log data loading and forward/backward pass time as `data_time` and `batch_time`
- Batch size is now more uniformly handled

### Changed

- The custom model `feature_dim` property is now a method
- Replace FeatureExtractor base class by the set of Protocols

### Fixed

- Datasets support symlinks again

## [0.3.1] - 2024-10-29

### Added

- The documentation is now available at https://docs.lightly.ai/train
- Support loading checkpoint weights with the `checkpoint` argument
- Log resolved training config to tensorboard and WandB

### Fixed

- Support single-channel images by converting them to RGB
- Log config instead of locals
- Skip pooling in DenseCLDino

## [0.3.0] - 2024-10-22

### Added

- Add Ultralytics model support
- Add SuperGradients PP-LiteSeg model support
- Save normalization transform arguments in checkpoints and automatically use them in
  the embed command
- Better argument validation
- Automatically configure `num_workers` based on available CPU cores
- Add faster and more memory efficient image dataset
- Log more image augmentations
- Log resolved config for CallbackArgs, LoggerArgs, MethodArgs, MethodTransformArgs, and
  OptimizerArgs
