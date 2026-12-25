(semantic-segmentation)=

# Semantic Segmentation

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/lightly-ai/lightly-train/blob/main/examples/notebooks/eomt_semantic_segmentation.ipynb)

```{note}
LightlyTrain now supports training **[DINOv3](semantic-segmentation-eomt-dinov3)** and DINOv2 models for semantic segmentation with the {py:func}`train_semantic_segmentation <lightly_train.train_semantic_segmentation>` function! The method is based on the
state-of-the-art segmentation model [EoMT](https://arxiv.org/abs/2503.19108) by
Kerssies et al. and reaches 59.1% mIoU with DINOv3 weights and 58.4% mIoU with DINOv2 weights on the ADE20k dataset.
```

(semantic-segmentation-benchmark-results)=

## Benchmark Results

Below we provide the model checkpoints and report the validation mIoUs and inference
latency of three different DINOv3 models fine-tuned on various datasets with
LightlyTrain. We also made the comparison to the results obtained in the original EoMT
paper, if available. You can check
[here](semantic-segmentation-eomt-dinov3-model-weights) for how to use these model
checkpoints for further fine-tuning.

The experiments, unless stated otherwise, generally follow the protocol in the original
EoMT paper, using a batch size of `16` and a learning rate of `1e-4`. The average
latency values were measured with model compilation using `torch.compile` on a single
NVIDIA T4 GPU with FP16 precision.

You can also explore inferencing with these model weights using our Colab notebook:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/lightly-ai/lightly-train/blob/main/examples/notebooks/eomt_semantic_segmentation.ipynb)

### COCO-Stuff

Patch size `16` models are more accurate but slower; patch size `32` models are faster
but slightly less accurate. Pick the variant that fits your speed/accuracy trade-off.

**Patch size 16** (higher accuracy, slower):

| Implementation | Model                       | Val mIoU | Avg. Latency (ms) | Params (M) | Input Size |
| -------------- | --------------------------- | -------- | ----------------- | ---------- | ---------- |
| LightlyTrain   | dinov3/vitt16-eomt-coco     | 37.9     | 6.0               | 6.0        | 512×512    |
| LightlyTrain   | dinov3/vitt16plus-eomt-coco | 39.5     | 6.4               | 7.7        | 512×512    |
| LightlyTrain   | dinov3/vits16-eomt-coco     | 45.0     | 11.3              | 21.6       | 512×512    |
| LightlyTrain   | dinov3/vitb16-eomt-coco     | 50.1     | 23.1              | 85.7       | 512×512    |
| LightlyTrain   | dinov3/vitl16-eomt-coco     | **52.5** | 49.0              | 303.2      | 512×512    |

**Patch size 32** (faster, lower accuracy):

| Implementation | Model                       | Val mIoU | Avg. Latency (ms) | Params (M) | Input Size |
| -------------- | --------------------------- | -------- | ----------------- | ---------- | ---------- |
| LightlyTrain   | dinov3/vitt32-eomt-coco     | 34.0     | 4.2               | 6.0        | 512×512    |
| LightlyTrain   | dinov3/vitt32plus-eomt-coco | 36.0     | 4.4               | 7.7        | 512×512    |
| LightlyTrain   | dinov3/vits32-eomt-coco     | 42.4     | 5.4               | 21.6       | 512×512    |
| LightlyTrain   | dinov3/vitb32-eomt-coco     | 48.3     | 9.4               | 85.7       | 512×512    |
| LightlyTrain   | dinov3/vitl32-eomt-coco     | **51.2** | 17.5              | 303.2      | 512×512    |

We trained with 12 epochs (~88k steps) on the COCO-Stuff dataset with `num_queries=200`
for EoMT.

(fig-miou-latency)=

![Semantic segmentation mIoU against latency](_static/images/semantic_segmentation/miou_against_latency.jpg)

### Cityscapes

| Implementation | Model                         | Val mIoU | Avg. Latency (ms) | Params (M) | Input Size |
| -------------- | ----------------------------- | -------- | ----------------- | ---------- | ---------- |
| LightlyTrain   | dinov3/vits16-eomt-cityscapes | 78.6     | 53.8              | 21.6       | 1024×1024  |
| LightlyTrain   | dinov3/vitb16-eomt-cityscapes | 81.0     | 114.9             | 85.7       | 1024×1024  |
| LightlyTrain   | dinov3/vitl16-eomt-cityscapes | **84.4** | 256.4             | 303.2      | 1024×1024  |
| Original EoMT  | dinov2/vitl16-eomt            | 84.2     | -                 | 319        | 1024×1024  |

We trained with 107 epochs (~20k steps) on the Cityscapes dataset with `num_queries=200`
for EoMT.

## Semantic Segmentation with EoMT

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/lightly-ai/lightly-train/blob/main/examples/notebooks/eomt_semantic_segmentation.ipynb)

Training a semantic segmentation model with LightlyTrain is straightforward and only
requires a few lines of code. See [data](#semantic-segmentation-data) for more details
on how to prepare your dataset.

### Train a Semantic Segmentation Model

If you don't have a dataset at hand, download a small ready-to-use example dataset:

```bash
# The images, masks and the config file for this task.
wget https://github.com/lightly-ai/coco128_yolo/releases/download/v0.0.3/semantic_segmentation.zip && unzip -q semantic_segmentation.zip
```

```python
import lightly_train

if __name__ == "__main__":
    lightly_train.train_semantic_segmentation(
        out="out/my_experiment",
        model="dinov2/vitl14-eomt",
        data="semantic_segmentation/config.yaml",
        steps=100,  # Small number of steps for demonstration, default is 40_000.
        batch_size=4,  # Small batch size for demonstration, default is 16.
    )
```

`data` also accepts a dictionary with the same keys as the YAML file, which is useful if
you want to set them programmatically. See [Data](#semantic-segmentation-data) for
details:

```python
import lightly_train

if __name__ == "__main__":
    lightly_train.train_semantic_segmentation(
        out="out/my_experiment",
        model="dinov2/vitl14-eomt", 
        data={
            "train": {
                "images": "my_data_dir/train/images",   # Path to training images
                "masks": "my_data_dir/train/masks",     # Path to training masks
            },
            "val": {
                "images": "my_data_dir/val/images",     # Path to validation images
                "masks": "my_data_dir/val/masks",       # Path to validation masks
            },
            "classes": {                                # Classes in the dataset                    
                0: "background",
                1: "car",
                2: "bicycle",
                # ...
            },
            # Optional, classes that are in the dataset but should be ignored during
            # training.
            "ignore_classes": [0], 
        },
    )
```

During training, both the

- best (with highest validation mIoU) and
- last (last validation round as determined by
  `save_checkpoint_args.save_every_num_steps`)

model weights are exported to `out/my_experiment/exported_models/`, unless disabled in
[`save_checkpoint_args`](settings/train_settings.md#save_checkpoint_args). You can use
these weights to continue fine-tuning on another task by loading the weights via the
[`model`](settings/train_settings.md#model) argument:

```python
import lightly_train

if __name__ == "__main__":
    lightly_train.train_semantic_segmentation(
        out="out/my_experiment",
        model="out/my_experiment/exported_models/exported_best.pt",  # Continue training from the best model
        data={...},
    )
```

```{note}
Check [here](semantic-segmentation-eomt-dinov3-model-weights) for how to use the LightlyTrain model checkpoints for further fine-tuning.
```

### Load the Trained Model from Checkpoint and Predict

After the training completes, you can load the best model checkpoints for inference like
this:

```python
import lightly_train

model = lightly_train.load_model("out/my_experiment/exported_models/exported_best.pt")
masks = model.predict("path/to/image.jpg")
# Masks is a tensor of shape (height, width) with class labels as values.
# It has the same height and width as the input image.
```

### Visualize the Result

After making the predictions with the model weights, you can visualize the predicted
masks like this:

```python skip_ruff
import matplotlib.pyplot as plt
import torch
from torchvision.io import read_image
from torchvision.utils import draw_segmentation_masks

image = read_image("path/to/image.jpg")
masks = torch.stack([masks == class_id for class_id in masks.unique()])
image_with_masks = draw_segmentation_masks(image, masks, alpha=0.6)
plt.imshow(image_with_masks.permute(1, 2, 0))
```

The predicted masks have shape `(height, width)` and each value corresponds to a class
ID as defined in the `classes` dictionary in the dataset.

(semantic-segmentation-eomt-dinov3)=

## Use EoMT with DINOv3

To fine-tune EoMT from DINOv3, you have to set `model` to one of the
[DINOv3 models](#dinov3-models).

```{note}
DINOv3 models are released under the [DINOv3 license](https://github.com/lightly-ai/lightly-train/blob/main/licences/DINOv3_LICENSE.md).
```

```python
import lightly_train

if __name__ == "__main__":
    lightly_train.train_semantic_segmentation(
        out="out/my_experiment",
        model="dinov3/vits16-eomt",
        data={
            "train": {
                "images": "my_data_dir/train/images",   # Path to training images
                "masks": "my_data_dir/train/masks",     # Path to training masks
            },
            "val": {
                "images": "my_data_dir/val/images",     # Path to validation images
                "masks": "my_data_dir/val/masks",       # Path to validation masks
            },
            "classes": {                                # Classes in the dataset                    
                0: "background",
                1: "car",
                2: "bicycle",
                # ...
            },
            # Optional, classes that are in the dataset but should be ignored during
            # training.
            "ignore_classes": [0], 
        },
    )
```

(semantic-segmentation-eomt-dinov3-patch-size)=

### Changing the Patch Size

Increasing the patch size is an effective way to speed up inference and training. The
patch size is encoded in the model name: for DINOv3 ViT models, `dinov3/vits16-eomt`
uses a patch size of 16, while `dinov3/vits32-eomt` uses a patch size of 32. To train at
a larger patch size, simply select a `vit*32` model:

```python
import lightly_train

if __name__ == "__main__":

    lightly_train.train_semantic_segmentation(
        out="out/my_experiment",
        model="dinov3/vits32-eomt-coco",
        # ...,
    )
```

The patch-32 checkpoints are derived from the corresponding patch-16 pretrained weights
by resizing the patch embedding using the method introduced in
[FlexiViT](https://arxiv.org/pdf/2212.08013), so the pretrained weights remain
compatible. The available models are listed
[here](#semantic-segmentation-benchmark-results) in the "Model" column of the tables.

As illustrated in this {ref}`figure <fig-miou-latency>`, increasing the patch size leads
to a significant speed-up with only a moderate impact on performance.

(semantic-segmentation-eomt-dinov3-model-weights)=

### Use the LightlyTrain Model Checkpoints

Now you can also start with the DINOv3 model checkpoints that LightlyTrain provides. The
models are listed [here](#semantic-segmentation-benchmark-results) in the "Model" column
of the tables.

```python
import lightly_train

if __name__ == "__main__":
    lightly_train.train_semantic_segmentation(
        out="out/my_experiment",
        model="dinov3/vits16-eomt-coco", # Use the COCO-Stuff model checkpoint for further fine-tuning
        data={...},
    )
```

(semantic-segmentation-output)=

## Out

The [`out`](settings/train_settings.md#out) argument specifies the output directory
where all training logs, model exports, and checkpoints are saved. It looks like this
after training:

```text
out/my_experiment
├── checkpoints
│   └── last.ckpt                                       # Last checkpoint
├── exported_models
|   └── exported_last.pt                                # Last model exported (unless disabled)
|   └── exported_best.pt                                # Best model exported (unless disabled)
├── events.out.tfevents.1721899772.host.1839736.0       # TensorBoard logs
└── train.log                                           # Training logs
```

The final model checkpoint is saved to `out/my_experiment/checkpoints/last.ckpt`. The
last and best model weights are exported to `out/my_experiment/exported_models/` unless
disabled in `save_checkpoint_args`.

```{tip}
Create a new output directory for each experiment to keep training logs, model exports,
and checkpoints organized.
```

(semantic-segmentation-data)=

## Data

Lightly**Train** supports training semantic segmentation models with images and masks.
Every image must have a corresponding mask whose filename either matches that of the
image (under a different directory) or follows a specific template pattern. The masks
must be PNG images in either grayscale integer format, where each pixel value
corresponds to a class ID, or multi-channel (e.g., RGB) format.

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
- dcm (DICOM)

For more details on LightlyTrain's support for data input, please check the
[Data Input](#data-input) page.

The following mask formats are supported:

- png

### Specify Mask Filepaths

We support two ways of specifying the mask filepaths in relation to the image filepaths:

1. Using the same filename as the image but under a different directory.
1. Using a template against the image filepath.

#### Using the Same Filename as the Image

We support loading masks that share the same filenames as their corresponding images
under different directories. Here is an example of such a directory structure with
training and validation images and masks:

```bash
my_data_dir
├── train
│   ├── images
│   │   ├── image0.jpg
│   │   └── image1.jpg
│   └── masks
│       ├── image0.png
│       └── image1.png
└── val
    ├── images
    |  ├── image2.jpg
    |  └── image3.jpg
    └── masks
       ├── image2.png
       └── image3.png
```

To train with this directory structure, set the `data` argument like this:

```python
import lightly_train

if __name__ == "__main__":
    lightly_train.train_semantic_segmentation(
        out="out/my_experiment",
        model="dinov2/vitl14-eomt",
        data={
            "train": {
                "images": "my_data_dir/train/images",   # Path to training images
                "masks": "my_data_dir/train/masks",     # Path to training masks
            },
            "val": {
                "images": "my_data_dir/val/images",     # Path to validation images
                "masks": "my_data_dir/val/masks",       # Path to validation masks
            },
            "classes": {                                # Classes in the dataset                    
                0: "background",
                1: "car",
                2: "bicycle",
                # ...
            },
            # Optional, classes that are in the dataset but should be ignored during
            # training.
            "ignore_classes": [0], 
        },
    )
```

The classes in the dataset must be specified in the `classes` dictionary. The keys are
the class IDs and the values are the class names. The class IDs must be identical to the
values in the mask images. All possible class IDs must be specified, otherwise
Lightly**Train** will raise an error if an unknown class ID is encountered. If you would
like to ignore some classes during training, you specify their class IDs in the
`ignore_classes` argument. The trained model will then not predict these classes.

#### Using a Template against the Image Filepath

We also support loading masks that follow a certain template against the corresponding
image filepath. For example, if you have the following directory structure:

```bash
my_data_dir
├── train
│   ├── images
│   │   ├── image0.jpg
│   │   └── image1.jpg
│   └── masks
│       ├── image0_mask.png
│       └── image1_mask.png
└── val
    ├── images
    |  ├── image2.jpg
    |  └── image3.jpg
    └── masks
       ├── image2_mask.png
       └── image3_mask.png
```

you could set the `data` argument like this:

```python
import lightly_train

if __name__ == "__main__":
    mask_file = "{image_path.parent.parent}/masks/{image_path.stem}_mask.png"
    lightly_train.train_semantic_segmentation(
        out="out/my_experiment",
        model="dinov2/vitl14-eomt",
        data={
            "train": {
                "images": "my_data_dir/train/images",
                "masks": mask_file,  # This will match masks with the same filename stem as the training image but with a `_mask` suffix in "my_data_dir/train/masks" in PNG format
            },
            "val": {
                "images": "my_data_dir/val/images", 
                "masks": mask_file,  # This will match masks with the same filename stem as the training image but with a `_mask` suffix in "my_data_dir/val/masks" in PNG format
            },
            "classes": {             # Classes in the dataset                    
                0: "background",
                1: "car",
                2: "bicycle",
                # ...
            },
            # Optional, classes that are in the dataset but should be ignored during
            # training.
            "ignore_classes": [0], 
        },
    )
```

The template string always uses `image_path` (of type `pathlib.Path`) to refer to the
filepath of the corresponding image. Only this parameter is allowed in the template
string, which is used to calculate the mask filepath.

### Specify Training Classes

We support two mask formats:

- Single-channel integer masks, where each integer value determines a label
- Multi-channel masks (e.g., RGB masks), where each pixel value determines a label

Use `classes` in the `data` dict to map class IDs to labels. In this document, a **class
ID** is a key in the `classes` dictionary and a **label** is its value.

#### Using Integer Masks

For single-channel integer masks (each pixel value is a label), the default is a direct
mapping from class IDs to label names:

```
    "classes": {                   
        0: "background",
        1: "car",
        2: "bicycle",
        # ...
    },
```

Alternatively, to merge multiple labels into one class during training, use a dictionary
like the following:

```
    "classes": {
        0: "background",
        1: {"name": "vehicle", "labels": [1, 2]}, # Merge label 1 and 2 into "vehicle" with class ID 1
        # ...
    },
```

Or:

```
    "classes": {
        0: {"name": "background", "labels": [0]},
        1: {"name": "vehicle", "labels": [1, 2]},
        # ...
    },
```

It is fine if original labels coincide with class IDs, as in the example. Only the class
IDs are used for the internal classes for training and prediction masks. Note that each
label can map to only **one** class ID.

#### Using Multi-channel Masks

For multi-channel masks, specify pixel values as lists of integer tuples (type
`list[tuple[int, ...]]`) in the `"labels"` field:

```
    "classes": {
        0: {"name": "unlabeled", "labels": [(0, 0, 0), (255, 255, 255)]}, # (0,0,0) and (255,255,255) will be mapped to class "unlabeled" with class ID 0
        1: {"name": "road", "labels": [(128, 128, 128)]},
    },
```

These pixel values are converted to class IDs internally during training. Predictions
are single-channel masks with those class IDs. Again, each label can map to only **one**
class ID, and you cannot mix integer and tuple-valued labels in a single `classes`
dictionary.

#### Loading Classes from a JSON File

Instead of specifying `classes` inline, you can pass a path to a `.json` file directly
as the `classes` value. The JSON file supports the same formats as the inline `classes`
dict.

**Simple format** — maps each class ID to a name (label defaults to the class ID):

```json
{
  "0": "background",
  "1": "airplane",
  "2": "car",
  "3": "bicycle"
}
```

**Single-channel with explicit labels** — merges multiple mask labels into one class:

```json
{
  "0": {"name": "background", "labels": [0, 1]},
  "1": {"name": "vehicle", "labels": [2, 3]}
}
```

**Multi-channel** — maps RGB (or other multi-channel) pixel tuples to class IDs:

```json
{
  "0": {"name": "background", "labels": [[0, 0, 0], [255, 255, 255]]},
  "1": {"name": "road", "labels": [[128, 128, 128]]}
}
```

Pass the path to this file as `classes`:

```python
import lightly_train

if __name__ == "__main__":
    lightly_train.train_semantic_segmentation(
        out="out/my_experiment",
        model="dinov2/vitl14-eomt",
        data={
            "train": {
                "images": "my_data_dir/train/images",
                "masks": "my_data_dir/train/masks",
            },
            "val": {
                "images": "my_data_dir/val/images",
                "masks": "my_data_dir/val/masks",
            },
            "classes": "my_data_dir/classes.json",  # Path to the JSON class mapping file
            "ignore_classes": [0],
        },
    )
```

(semantic-segmentation-model)=

## Model

The [`model`](settings/train_settings.md#model) argument defines the model used for
semantic segmentation training. The following models are available:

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

(dinov3-models)=

```{dropdown} DINOv3 ViT backbones
---
open:
---
- `dinov3/vitt32-eomt-coco` (fine-tuned on COCO-Stuff)
- `dinov3/vitt32plus-eomt-coco` (fine-tuned on COCO-Stuff)
- `dinov3/vits32-eomt-coco` (fine-tuned on COCO-Stuff)
- `dinov3/vitb32-eomt-coco` (fine-tuned on COCO-Stuff)
- `dinov3/vitl32-eomt-coco` (fine-tuned on COCO-Stuff)
- `dinov3/vitt16-eomt-coco` (fine-tuned on COCO-Stuff)
- `dinov3/vitt16plus-eomt-coco` (fine-tuned on COCO-Stuff)
- `dinov3/vits16-eomt-coco` (fine-tuned on COCO-Stuff)
- `dinov3/vitb16-eomt-coco` (fine-tuned on COCO-Stuff)
- `dinov3/vitl16-eomt-coco` (fine-tuned on COCO-Stuff)
- `dinov3/vits16-eomt-cityscapes` (fine-tuned on Cityscapes)
- `dinov3/vitb16-eomt-cityscapes` (fine-tuned on Cityscapes)
- `dinov3/vitl16-eomt-cityscapes` (fine-tuned on Cityscapes)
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

(semantic-segmentation-logging)=

(semantic-segmentation-mlflow)=

(semantic-segmentation-tensorboard)=

(semantic-segmentation-wandb)=

## Logging

See [](train-settings-logging) on how to configure logging.

(semantic-segmentation-resume-training)=

## Resume Training

See [](train-settings-resume-training) on how to resume training.

(semantic-segmentation-pretrain-finetune)=

## Pretrain and Fine-tune a Semantic Segmentation Model

To further improve the performance of your semantic segmentation model, you can first
pretrain a DINOv2 model on unlabeled data using self-supervised learning and then
fine-tune it on your segmentation dataset. This is especially useful if your dataset is
only partially labeled or if you have access to a large amount of unlabeled data.

The following example shows how to pretrain and fine-tune the model: pretrain with
{py:func}`pretrain <lightly_train.pretrain>`, then pass the pretrained weights to
fine-tuning through the
[`backbone_weights`](settings/train_settings.md#backbone_weights) key of
[`model_args`](settings/train_settings.md#model_args). Check out the page on
[DINOv2](#methods-dinov2) to learn more about pretraining DINOv2 models on unlabeled
data.

```python
import lightly_train

if __name__ == "__main__":
    # Pretrain a DINOv2 model.
    lightly_train.pretrain(
        out="out/my_pretrain_experiment",
        data="my_pretrain_data_dir",
        model="dinov2/vitl14",
        method="dinov2",
    )

    # Fine-tune the DINOv2 model for semantic segmentation.
    lightly_train.train_semantic_segmentation(
        out="out/my_experiment",
        model="dinov2/vitl14-eomt",
        model_args={
            # Path to your pretrained DINOv2 model.
            "backbone_weights": "out/my_pretrain_experiment/exported_models/exported_best.pt",
        },
        data={
            "train": {
                "images": "my_data_dir/train/images",   # Path to training images
                "masks": "my_data_dir/train/masks",     # Path to training masks
            },
            "val": {
                "images": "my_data_dir/val/images",     # Path to validation images
                "masks": "my_data_dir/val/masks",       # Path to validation masks
            },
            "classes": {                                # Classes in the dataset                    
                0: "background",
                1: "car",
                2: "bicycle",
                # ...
            },
            # Optional, classes that are in the dataset but should be ignored during
            # training.
            "ignore_classes": [0], 
        },
    )
```

(semantic-segmentation-transform-args)=

(semantic-segmentation-transform-arguments)=

## Default Image Transform Arguments

The following are the default image transform arguments. See
[`transform_args`](settings/train_settings.md#transform_args) and
[](train-settings-transforms) on how to customize transform settings.

`````{dropdown} EoMT DINOv2 Default Transform Arguments
````{dropdown} Train
```{include} _auto/dinov2eomtsemanticsegmentationtrain_train_transform_args.md
```
````
````{dropdown} Val
```{include} _auto/dinov2eomtsemanticsegmentationtrain_val_transform_args.md
```
````
`````

`````{dropdown} EoMT DINOv3 Default Transform Arguments
````{dropdown} Train
```{include} _auto/dinov3eomtsemanticsegmentationtrain_train_transform_args.md
```
````
````{dropdown} Val
```{include} _auto/dinov3eomtsemanticsegmentationtrain_val_transform_args.md
```
````
`````

(semantic-segmentation-onnx)=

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

See {py:meth}`~.DINOv3EoMTSemanticSegmentation.export_onnx` for all available options
when exporting to ONNX.

The following notebook shows how to export a model to ONNX in Colab:
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/lightly-ai/lightly-train/blob/main/examples/notebooks/eomt_semantic_segmentation_export.ipynb)

(semantic-segmentation-tensorrt)=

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

See {py:meth}`~.DINOv3EoMTSemanticSegmentation.export_tensorrt` for all available
options when exporting to TensorRT.

You can also learn more about exporting EoMT to TensorRT using our Colab notebook:
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/lightly-ai/lightly-train/blob/main/examples/notebooks/eomt_semantic_segmentation_export.ipynb)
