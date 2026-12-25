(panoptic-segmentation)=

# Panoptic Segmentation

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/lightly-ai/lightly-train/blob/main/examples/notebooks/eomt_panoptic_segmentation.ipynb)

```{note}
LightlyTrain now supports training **DINOv2** and **DINOv3**-based panoptic
segmentation models with the [EoMT architecture](https://arxiv.org/abs/2503.19108) by
Kerssies et al.!
```

(panoptic-segmentation-benchmark-results)=

## Benchmark Results

Below we provide the models and report the validation panoptic quality (PQ) and
inference latency of different DINOv3 models fine-tuned on COCO with LightlyTrain. You
can check [here](panoptic-segmentation-train) how to use these models for further
fine-tuning.

You can also explore running inference and training these models using our Colab
notebook:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/lightly-ai/lightly-train/blob/main/examples/notebooks/eomt_panoptic_segmentation.ipynb)

### COCO

| Implementation                       | Model                                 | Val PQ   | Avg. Latency (ms) | Params (M) | Input Size |
| ------------------------------------ | ------------------------------------- | -------- | ----------------- | ---------- | ---------- |
| LightlyTrain                         | dinov3/vitt16-eomt-panoptic-coco      | 38.0     | 13.5              | 6.0        | 640×640    |
| LightlyTrain                         | dinov3/vitt16plus-eomt-panoptic-coco  | 41.4     | 14.1              | 7.7        | 640×640    |
| LightlyTrain                         | dinov3/vits16-eomt-panoptic-coco      | 46.8     | 21.2              | 23.4       | 640×640    |
| LightlyTrain                         | dinov3/vitb16-eomt-panoptic-coco      | 53.2     | 39.4              | 92.5       | 640×640    |
| LightlyTrain                         | dinov3/vitl16-eomt-panoptic-coco      | 57.0     | 80.1              | 315.1      | 640×640    |
| LightlyTrain                         | dinov3/vitl16-eomt-panoptic-coco-1280 | **59.0** | 500.1             | 315.1      | 1280×1280  |
| EoMT (CVPR 2025 paper, current SOTA) | dinov3/vitl16-eomt-panoptic-coco-1280 | 58.9     | -                 | 315.1      | 1280×1280  |

Training follows the protocol in the original
[EoMT paper](https://arxiv.org/abs/2503.19108). Tiny models are trained for 360K steps
(48 epochs), small and base models for 180K steps (24 epochs) and large models for 90K
steps (12 epochs) on the COCO dataset with batch size `16` and learning rate `2e-4`. The
average latency values were measured with model compilation using `torch.compile` on a
single NVIDIA T4 GPU with FP16 precision.

(panoptic-segmentation-train)=

## Train a Panoptic Segmentation Model

Training a panoptic segmentation model with LightlyTrain is straightforward and only
requires a few lines of code using the
{py:func}`train_panoptic_segmentation <lightly_train.train_panoptic_segmentation>`
function. See [data](#panoptic-segmentation-data) for more details on how to prepare
your dataset.

If you don't have a dataset at hand, download a small ready-to-use example dataset:

```bash
# The images, annotations and the config file for this task.
wget https://github.com/lightly-ai/coco128_yolo/releases/download/v0.0.3/panoptic_segmentation.zip && unzip -q panoptic_segmentation.zip
```

```python
import lightly_train

if __name__ == "__main__":
    lightly_train.train_panoptic_segmentation(
        out="out/my_experiment",
        model="dinov3/vitl16-eomt-panoptic-coco",
        data="panoptic_segmentation/config.yaml",
        steps=100,  # Small number of steps for demonstration, default is 90_000.
        batch_size=4,  # Small batch size for demonstration, default is 16.
    )
```

`data` also accepts a dictionary with the same keys as the YAML file, which is useful if
you want to set them programmatically. See [Data](#panoptic-segmentation-data) for
details:

```python
import lightly_train

if __name__ == "__main__":
    lightly_train.train_panoptic_segmentation(
        out="out/my_experiment",
        model="dinov3/vitl16-eomt-panoptic-coco", 
        data={
            "train": {
                "images": "images/train",   # Path to train images
                "masks": "annotations/train", # Path to train mask images
                "annotations": "annotations/train.json", # Path to train COCO-style annotations
            },
            "val": {
                "images": "images/val", # Path to val images
                "masks": "annotations/val", # Path to val mask images
                "annotations": "annotations/val.json", # Path to val COCO-style annotations
            },
        },
    )
```

During training, the best and last model weights are exported to
`out/my_experiment/exported_models/`, unless disabled in
[`save_checkpoint_args`](settings/train_settings.md#save_checkpoint_args):

- best (highest validation PQ): `exported_best.pt`
- last: `exported_last.pt`

You can use these weights to continue fine-tuning on another dataset by loading the
weights via the [`model`](settings/train_settings.md#model) argument
(`model="<checkpoint path>"`):

```python
import lightly_train

if __name__ == "__main__":
    lightly_train.train_panoptic_segmentation(
        out="out/my_experiment",
        model="out/my_experiment/exported_models/exported_best.pt",  # Continue training from the best model
        data={...},
    )
```

(panoptic-segmentation-inference)=

### Load the Trained Model from Checkpoint and Predict

After the training completes, you can load the best model checkpoints for inference like
this:

```python
import lightly_train

model = lightly_train.load_model("out/my_experiment/exported_models/exported_best.pt")
results = model.predict("image.jpg")
results["masks"]    # Masks with (class_label, segment_id) for each pixel, tensor of
                    # shape (height, width, 2). Height and width correspond to the
                    # original image size.
results["segment_ids"]    # Segment ids, tensor of shape (num_segments,).
results["scores"]   # Confidence scores, tensor of shape (num_segments,)
```

Or use one of the pretrained models directly from LightlyTrain:

```python
import lightly_train

model = lightly_train.load_model("dinov3/vitl16-eomt-panoptic-coco")
results = model.predict("image.jpg")
```

### Visualize the Predictions

You can visualize the predicted masks like this:

```python skip_ruff
import matplotlib.pyplot as plt
import torch
from torchvision.io import read_image
from torchvision.utils import draw_segmentation_masks

image = read_image("image.jpg")
masks = results["masks"]
segment_ids = results["segment_ids"]
masks = torch.stack([masks[..., 1] == -1] + [masks[..., 1] == segment_id for segment_id in segment_ids])
colors = [(0, 0, 0)] + [[int(color * 255) for color in plt.cm.tab20c(i / len(segment_ids))[:3]] for i in range(len(segment_ids))]
image_with_masks = draw_segmentation_masks(image, masks, colors=colors, alpha=1.0)
plt.imshow(image_with_masks.permute(1, 2, 0))
```

<!--

# Figure created with

import lightly_train
import matplotlib.pyplot as plt
import torch
from torchvision.io import read_image
from torchvision.utils import draw_segmentation_masks
from pathlib import Path

image_path = "/datasets/coco/images/val2017/000000070254.jpg"
model = lightly_train.load_model("251209_dinov3_vitl16_eomt_panoptic_coco_1280/exported_models/exported_best.pt")
results = model.predict(image_path)
masks = results["masks"]
segment_ids = results["segment_ids"]

image = read_image(image_path)
masks = torch.stack([masks[..., 1] == -1] + [masks[..., 1] == segment_id for segment_id in segment_ids])
colors = [(0, 0, 0)] + [[int(color * 255) for color in plt.cm.hsv(i / len(segment_ids))[:3]] for i in range(len(segment_ids))]
image_with_masks = draw_segmentation_masks(image, masks, colors=colors, alpha=1.0)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))
ax1.imshow(image.permute(1, 2, 0))
ax2.imshow(image_with_masks.permute(1, 2, 0))
ax1.axis("off")
ax2.axis("off")
fig.savefig(f"panoptic_segmentation_result_{Path(image_path).stem}_.png", bbox_inches="tight")
-->

```{figure} /_static/images/panoptic_segmentation/train.jpg
```

(panoptic-segmentation-data)=

## Data

Lightly**Train** supports panoptic segmentation datasets in COCO format. Every image
must have a corresponding mask image that encodes the segmentation class and segment ID
for each pixel. The dataset must also include COCO-style JSON annotation files that
define the thing and stuff classes and list the individual segments for each image. See
the [COCO Panoptic Segmentation format](https://cocodataset.org/#format-data) for more
details.

The `data` argument accepts either a dictionary or a path to a YAML file containing the
same configuration. When loading from YAML, relative paths are resolved relative to the
YAML file, while relative paths in a dictionary are resolved relative to the current
working directory. Unknown top-level YAML keys are ignored, but unknown nested keys
still raise a validation error. Training uses the `train` and `val` splits.

The following image formats are supported:

- jpg
- jpeg
- png
- ppm
- bmp
- pgm
- tif
- tiff
- webp

Your dataset directory must be organized like this:

```text
my_data_dir/
├── images
│   ├── train
│   │   ├── image1.jpg
│   │   ├── image2.jpg
│   │   └── ...
│   └── val
│       ├── image1.jpg
│       ├── image2.jpg
│       └── ...
└── annotations
    ├── train
    │   ├── image1.png
    │   ├── image2.png
    │   └── ...
    ├── train.json
    ├── val
    │   ├── image1.png
    │   ├── image2.png
    │   └── ...
    └── val.json
```

The directories can have any name, as long as the paths are correctly specified in the
`data` argument.

See the
[Colab notebook](https://colab.research.google.com/github/lightly-ai/lightly-train/blob/main/examples/notebooks/eomt_panoptic_segmentation.ipynb)
for an example dataset and how to set up the data for training.

(panoptic-segmentation-model)=

## Model

The [`model`](settings/train_settings.md#model) argument defines the model used for
panoptic segmentation training. The following models are available:

Unless noted otherwise, all `dinov2/`-prefixed and `dinov3/`-prefixed model backbones
are initialized from weights pretrained by Meta through
[DINOv2](https://github.com/facebookresearch/dinov2?tab=readme-ov-file#pretrained-models)
and
[DINOv3](https://github.com/facebookresearch/dinov3/tree/main?tab=readme-ov-file#pretrained-models),
respectively. Non-EUPE DINOv3 models with `vitt16` and `vitt16plus` backbones use
Lightly-pretrained weights, while `eupe`-postfixed and `lingbot`-postfixed variants use
[EUPE weights](https://github.com/facebookresearch/EUPE) and
[LingBot Vision weights](https://github.com/Robbyant/lingbot-vision), respectively.

DINOv3 models are under the
[DINOv3 license](https://github.com/facebookresearch/dinov3?tab=License-1-ov-file). EUPE
variants are under the
[FAIR Noncommercial Research License](https://github.com/facebookresearch/EUPE?tab=License-1-ov-file).
LingBot Vision weights are released under the
[Apache 2.0 license](https://github.com/Robbyant/lingbot-vision?tab=Apache-2.0-1-ov-file);
as they are built on DINOv3, the terms of the
[DINOv3 license](https://github.com/facebookresearch/dinov3?tab=License-1-ov-file) also
apply to these models.

```{dropdown} DINOv3 ViT backbones
---
open:
---
- `dinov3/vitt16-eomt-panoptic-coco` (fine-tuned on COCO)
- `dinov3/vitt16plus-eomt-panoptic-coco` (fine-tuned on COCO)
- `dinov3/vits16-eomt-panoptic-coco` (fine-tuned on COCO)
- `dinov3/vitb16-eomt-panoptic-coco` (fine-tuned on COCO)
- `dinov3/vitl16-eomt-panoptic-coco` (fine-tuned on COCO)
- `dinov3/vitl16-eomt-panoptic-coco-1280` (fine-tuned on COCO with 1280x1280 input size)
- `dinov3/vitt16-eomt`
- `dinov3/vitt16plus-eomt`
- `dinov3/vits16-eomt`
- `dinov3/vits16plus-eomt`
- `dinov3/vitb16-eomt`
- `dinov3/vitl16-eomt`
- `dinov3/vitl16plus-eomt`
- `dinov3/vith16plus-eomt`
- `dinov3/vit7b16-eomt`
```

```{dropdown} DINOv3 ViT backbones with EUPE weights
- `dinov3/vitt16-eupe-eomt`
- `dinov3/vits16-eupe-eomt`
- `dinov3/vitb16-eupe-eomt`
```

```{dropdown} DINOv3 ViT backbones with LingBot Vision weights
- `dinov3/vits16-lingbot-eomt`
- `dinov3/vitb16-lingbot-eomt`
- `dinov3/vitl16-lingbot-eomt`
```

```{dropdown} DINOv2 ViT backbones
- `dinov2/vits14-eomt`
- `dinov2/vitb14-eomt`
- `dinov2/vitl14-eomt`
- `dinov2/vitg14-eomt`
```

## Training Settings

See [](train-settings) on how to configure training settings.

(panoptic-segmentation-logging)=

(panoptic-segmentation-mlflow)=

(panoptic-segmentation-tensorboard)=

(panoptic-segmentation-wandb)=

## Logging

See [](train-settings-logging) on how to configure logging.

(panoptic-segmentation-resume-training)=

## Resume Training

See [](train-settings-resume-training) on how to resume training.

(panoptic-segmentation-transform-args)=

## Default Image Transform Arguments

The following are the default image transform arguments. See
[`transform_args`](settings/train_settings.md#transform_args) and
[](train-settings-transforms) on how to customize transform settings.

`````{dropdown} EoMT Panoptic Segmentation DINOv3 Default Transform Arguments
````{dropdown} Train
```{include} _auto/dinov3eomtpanopticsegmentationtrain_train_transform_args.md
```
````
````{dropdown} Val
```{include} _auto/dinov3eomtpanopticsegmentationtrain_val_transform_args.md
```
````
`````

`````{dropdown} EoMT Panoptic Segmentation DINOv2 Default Transform Arguments
````{dropdown} Train
```{include} _auto/dinov2eomtpanopticsegmentationtrain_train_transform_args.md
```
````
````{dropdown} Val
```{include} _auto/dinov2eomtpanopticsegmentationtrain_val_transform_args.md
```
````
`````

(panoptic-segmentation-onnx)=

## Exporting a Checkpoint to ONNX

[Open Neural Network Exchange (ONNX)](https://en.wikipedia.org/wiki/Open_Neural_Network_Exchange)
is a standard format for representing machine learning models in a framework independent
manner. In particular, it is useful for deploying our models on edge devices where
PyTorch is not available.

### Requirements

Exporting to ONNX requires some additional packages to be installed. Namely

- [onnx](https://pypi.org/project/onnx/)
- [onnxruntime](https://pypi.org/project/onnxruntime/) if `verify` is set to `True`.
- [onnxslim](https://pypi.org/project/onnxslim/) if `simplify` is set to `True`.

You can install them with:

```bash
pip install "lightly-train[onnx,onnxruntime,onnxslim]"
```

The following example shows how to export a previously trained model to ONNX.

```python
import lightly_train

# Instantiate the model from a checkpoint.
model = lightly_train.load_model("out/my_experiment/exported_models/exported_best.pt")

# Export to ONNX.
model.export_onnx(
    out="out/my_experiment/exported_models/model.onnx",
    # precision="fp16", # Export model with FP16 weights for smaller size and faster inference.
)
```

See {py:meth}`~.DINOv3EoMTPanopticSegmentation.export_onnx` for all available options
when exporting to ONNX.

The following notebook shows how to export a model to ONNX in Colab:
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/lightly-ai/lightly-train/blob/main/examples/notebooks/eomt_panoptic_segmentation_export.ipynb)

(panoptic-segmentation-tensorrt)=

## Exporting a Checkpoint to TensorRT

TensorRT engines are built from an ONNX representation of the model. The
`export_tensorrt` method internally exports the model to ONNX (see the ONNX export
section above) before building a [TensorRT](https://developer.nvidia.com/tensorrt)
engine for fast GPU inference.

### Requirements

TensorRT is not part of LightlyTrain’s dependencies and must be installed separately.
Installation depends on your OS, Python version, GPU, and NVIDIA driver/CUDA setup. See
the
[TensorRT documentation](https://docs.nvidia.com/deeplearning/tensorrt/latest/installing-tensorrt/installing.html)
for more details.

TensorRT 11 is not supported yet. On CUDA 12.x systems you can often install the Python
package via:

```bash
pip install "tensorrt-cu12<11"
```

```python
import lightly_train

# Instantiate the model from a checkpoint.
model = lightly_train.load_model("out/my_experiment/exported_models/exported_best.pt")

# Export to TensorRT from an ONNX file.
model.export_tensorrt(
    out="out/my_experiment/exported_models/model.trt", # TensorRT engine destination.
    # precision="fp16", # Export model with FP16 weights for smaller size and faster inference.
)
```

See {py:meth}`~.DINOv3EoMTPanopticSegmentation.export_tensorrt` for all available
options when exporting to TensorRT.

You can also learn more about exporting EoMT to TensorRT using our Colab notebook:
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/lightly-ai/lightly-train/blob/main/examples/notebooks/eomt_panoptic_segmentation_export.ipynb)
