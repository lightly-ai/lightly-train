(instance-segmentation-ltdetrv2)=

# LTDETRv2 (NEW)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/lightly-ai/lightly-train/blob/main/examples/notebooks/ltdetr_instance_segmentation.ipynb)

```{note}
LightlyTrain's **LTDETRv2** now also supports instance segmentation! It significantly outperforms YOLO11 and achieves the best accuracy-vs-parameter-count trade-off among current SOTA instance segmentation models!
```

(instance-segmentation-ltdetrv2-benchmark-results)=

## Benchmark Results

Below we provide the model checkpoints and report the validation mAP<sub>50:95</sub> and
inference latency of the LTDETRv2 instance segmentation family, fine-tuned on the COCO
dataset. You can check [here](instance-segmentation-ltdetrv2-train) for how to use these
model checkpoints for further fine-tuning.

You can also explore running inference and training these models using our Colab
notebook:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/lightly-ai/lightly-train/blob/main/examples/notebooks/ltdetr_instance_segmentation.ipynb)

### COCO

![Instance segmentation accuracy vs. parameter count with TensorRT FP16](/_static/images/instance_segmentation/benchmark_params_map_fp16.png)

| Implementation | Model               | Val mAP<sub>50:95</sub> mask | Avg. Latency (ms) | Input Size |
| -------------- | ------------------- | :--------------------------: | :---------------: | :--------: |
| LightlyTrain   | ltdetrv2-seg-s-coco |             42.7             |       6.96        |  640×640   |
| LightlyTrain   | ltdetrv2-seg-m-coco |             45.8             |       9.82        |  640×640   |
| LightlyTrain   | ltdetrv2-seg-l-coco |             47.5             |       11.41       |  640×640   |
| LightlyTrain   | ltdetrv2-seg-x-coco |             47.9             |       12.06       |  640×640   |

Training follows the protocol in the original
[EdgeCrafter](https://arxiv.org/abs/2603.18739) paper. All models use the default
LTDETRv2 instance segmentation training settings: batch size `32` and learning rate
`5e-4`. The `s` and `m` sizes train for 273,504 steps (~74 epochs), while the `l` and
`x` sizes train for 184,800 steps (~50 epochs). The average latency values were measured
using TensorRT version `10.13.3.9` and FP16 precision on a Nvidia T4 GPU with batch size
1\.

(instance-segmentation-ltdetrv2-train)=

## Train an LTDETRv2 Instance Segmentation Model

Training an instance segmentation model with LightlyTrain is straightforward and only
requires a few lines of code using the
{py:func}`train_instance_segmentation <lightly_train.train_instance_segmentation>`
function. See [data](#instance-segmentation-ltdetrv2-data) for more details on how to
prepare your dataset.

If you don't have a dataset at hand, download a small ready-to-use example dataset:

```bash
# The images, labels and the config file for this task.
wget https://github.com/lightly-ai/coco128_yolo/releases/download/v0.0.3/instance_segmentation.zip && unzip -q instance_segmentation.zip
```

```python
import lightly_train

if __name__ == "__main__":
    lightly_train.train_instance_segmentation(
        out="out/my_experiment",
        model="ltdetrv2-seg-s-coco",
        data="instance_segmentation/config.yaml",
        steps=100,  # Small number of steps for demonstration, default is 273_504.
        batch_size=4,  # Small batch size for demonstration, default is 32.
    )
```

`data` also accepts a dictionary with the same keys as the YAML file, which is useful if
you want to set them programmatically. See [Data](#instance-segmentation-ltdetrv2-data)
for details:

```python
import lightly_train

if __name__ == "__main__":
    lightly_train.train_instance_segmentation(
        out="out/my_experiment",
        model="ltdetrv2-seg-s-coco",
        data={
            "format": "yolo",           # either "yolo" or "coco"
            "path": "my_data_dir",      # Root directory of the dataset
            "train": "images/train",    # Training images, relative to "path" (i.e. my_data_dir/images/train)
            "val": "images/val",        # Validation images, relative to "path" (i.e. my_data_dir/images/val)
            "names": {                  # Classes in the dataset
                0: "background",
                1: "car",
                2: "bicycle",
                # ...
            },
            # Optional, classes that are in the dataset but should be ignored during
            # training.
            # "ignore_classes": [0],
            #
            # Optional, skip images without label files. By default, these are included
            # as negative samples.
            # "skip_if_label_file_missing": True,
        },
    )
```

During training, the best and last model weights are exported to
`out/my_experiment/exported_models/`, unless disabled in
[`save_checkpoint_args`](../settings/train_settings.md#save_checkpoint_args):

- best (highest validation mask mAP): `exported_best.pt`
- last: `exported_last.pt`

You can use these weights to continue fine-tuning on another dataset by loading the
weights via the [`model`](../settings/train_settings.md#model) argument
(`model="<checkpoint path>"`):

```python
import lightly_train

if __name__ == "__main__":
    lightly_train.train_instance_segmentation(
        out="out/my_experiment",
        model="out/my_experiment/exported_models/exported_best.pt",  # Continue training from the best model
        data={...},
    )
```

(instance-segmentation-ltdetrv2-inference)=

### Load the Trained Model from Checkpoint and Predict

After the training completes, you can load the best model checkpoints for inference like
this:

```python
import lightly_train

model = lightly_train.load_model("out/my_experiment/exported_models/exported_best.pt")
results = model.predict("image.jpg")
results.labels   # Class labels, tensor of shape (num_instances,)
results.bboxes   # Bounding boxes in (xmin, ymin, xmax, ymax) absolute pixel
                 # coordinates of the original image. Tensor of shape (num_instances, 4).
results.masks    # Binary masks, tensor of shape (num_instances, height, width).
                 # Height and width correspond to the original image size.
results.scores   # Confidence scores, tensor of shape (num_instances,)
```

Or use one of the pretrained models directly from LightlyTrain:

```python
import lightly_train

model = lightly_train.load_model("ltdetrv2-seg-s-coco")
results = model.predict("image.jpg")
```

Predictions can be filtered by indexing them with a boolean mask.

```python skip_ruff
confident = results[results.scores > 0.8]   # Keep only high-confidence instances
people = results[results.labels == 0]       # Keep only one class
confident.num_instances                     # Number of remaining instances
```

### Visualize the Predictions

You can visualize the predicted masks and boxes like this:

```python skip_ruff
import matplotlib.pyplot as plt
from torchvision.io import read_image
from torchvision.utils import draw_bounding_boxes, draw_segmentation_masks

image = read_image("image.jpg")
image_with_masks = draw_segmentation_masks(image, masks=results.masks, alpha=0.6)
image_with_instances = draw_bounding_boxes(
    image_with_masks,
    boxes=results.bboxes,
    labels=[model.classes[label.item()] for label in results.labels],
)
plt.imshow(image_with_instances.permute(1, 2, 0))
```

### Improving Small Instance Segmentation

Segmenting small instances in high-resolution images can be challenging because they may
occupy only a few pixels when the image is resized to the model's input resolution. To
address this, we support Slicing Aided Hyper Inference (SAHI) allowing the model to make
predictions from overlapping tiles of the original image at full resolution and then
merge the predictions.

Using tiled inference requires no extra setup:

```python
import lightly_train

model = lightly_train.load_model("ltdetrv2-seg-s-coco")
results = model.predict_sahi(image="image.jpg")
results.labels   # Class labels, tensor of shape (num_instances,)
results.bboxes   # Bounding boxes in (xmin, ymin, xmax, ymax) absolute pixel
                 # coordinates of the original image. Tensor of shape (num_instances, 4).
results.masks    # Binary masks, tensor of shape (num_instances, height, width).
                 # Height and width correspond to the original image size.
results.scores   # Confidence scores, tensor of shape (num_instances,)
```

You can customize the behavior of {py:meth}`~.LTDETRInstanceSegmentation.predict_sahi`
via the following parameters:

- `overlap`: Fraction of overlap between neighboring tiles. Higher values increase
  small-instance recall but also increase computation.
- `threshold`: Minimum confidence score required to keep a predicted instance.
- `nms_iou_threshold`: Mask IoU threshold used for class-aware non-maximum suppression
  when merging predictions coming from different tiles.
- `global_local_iou_threshold`: Our SAHI-style inference combines predictions from both
  the *global* (full-image) view and the *local* tiles. To avoid duplicate instances, a
  tile prediction is suppressed when its mask IoU with a same-class prediction from the
  global view exceeds `global_local_iou_threshold`.
- `batch_size`: Number of tiles processed per forward pass. Defaults to `None`, which
  processes all tiles at once; lower it to reduce peak memory usage.

Use {py:meth}`~.LTDETRInstanceSegmentation.predict_sahi_batch` to run tiled inference on
multiple images at once.

(instance-segmentation-ltdetrv2-data)=

## Data

Lightly**Train** supports training instance segmentation models with images and polygon
masks. We support inputs in either the [YOLO](#instance-segmentation-ltdetrv2-data-yolo)
or [COCO](#instance-segmentation-ltdetrv2-data-coco) instance segmentation formats.

We specify the training data with a `data` dictionary:

```python
import lightly_train

lightly_train.train_instance_segmentation(
    ...,
    data={
        "format": ...,           # either "yolo" or "coco"
        "ignore_classes": [...], # optional list of class IDs that should be skipped during training
         # format specific options
    },
)
```

The `format` key is optional and defaults to `"yolo"` if omitted. Instead of a
dictionary, you can also pass a path to a YAML file containing the same configuration.
Relative paths in YAML-backed configs are resolved relative to the YAML file, while
relative paths in a dictionary are resolved relative to the current working directory.
Unknown top-level YAML keys are ignored, but unknown nested keys still raise a
validation error. Training uses the `train` and `val` splits; optional `test` entries
are accepted by the data config for compatibility but are not used during training.

If you would like to skip specific classes during training, add their IDs to the
optional `ignore_classes` list. The trainer omits these classes from loss computation
and the exported model does not predict them.

(instance-segmentation-ltdetrv2-data-yolo)=

### YOLO format

For the YOLO format, every image has a corresponding label file with the `.txt`
extension. Each line in the label file represents one object and contains the class ID
followed by normalized polygon coordinates `(x1, y1, x2, y2, ...)`. An example
annotation file for an image with two objects looks like this:

```text
0 0.782016 0.986521 0.937078 0.874167 0.957297 0.782021 0.950562 0.739333
1 0.557859 0.143813 0.487078 0.0314583 0.859547 0.00897917 0.985953 0.130333 0.984266 0.184271
```

Your dataset directory should be organized like this:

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
└── labels
    ├── train
    │   ├── image1.txt
    │   ├── image2.txt
    │   └── ...
    └── val
        ├── image1.txt
        ├── image2.txt
        └── ...
```

Alternatively, the splits can also be at the top level:

```text
my_data_dir/
├── train
│   ├── images
│   │   ├── image1.jpg
│   │   ├── image2.jpg
│   │   └── ...
│   └── labels
│       ├── image1.txt
│       ├── image2.txt
│       └── ...
└── val
    ├── images
    │   ├── image1.jpg
    │   ├── image2.jpg
    │   └── ...
    └── labels
        ├── image1.txt
        ├── image2.txt
        └── ...
```

Each class in the dataset must be listed in the `names` dictionary. The keys are the
class IDs used inside the YOLO annotations and the values are the human-readable class
names. Any class IDs that appear in the label files but are not present in the
dictionary are silently ignored.

#### Missing Labels

There are three cases in which an image may not have any corresponding labels:

1. The label file is missing.
1. The label file is empty.
1. The label file only contains annotations for classes that are in `ignore_classes`.

LightlyTrain treats all three cases as "negative" samples and includes the images in
training with an empty list of segmentation masks.

If you would like to exclude images without label files from training, you can set the
`skip_if_label_file_missing` argument in the `data` configuration. This only excludes
images without a label file (case 1) but still includes cases 2 and 3 as negative
samples.

#### Example

```python
import lightly_train

lightly_train.train_instance_segmentation(
    ...,
    data={
        "format": "yolo",
        "path": "my_data_dir",
        "train": "images/train",
        "val": "images/val",
        "names": {...},
        "skip_if_label_file_missing": True, # Skip images without label files.
    }
)
```

(instance-segmentation-ltdetrv2-data-coco)=

### COCO format

For the COCO format, every split has a separate annotations JSON file. It specifies
which images and classes belong to the split and contains the polygon masks. The
structure of such a file is as follows:

```json
{
    "images": [
        {
            "id": 1,
            "file_name": "image1.jpg",
            "width": 640,
            "height": 480
        },
        {
            "id": 2,
            "file_name": "image2.jpg",
            "width": 640,
            "height": 480
        }
    ],
    "categories": [
        {
            "id": 0,
            "name": "cat"
        },
        {
            "id": 1,
            "name": "dog"
        }
    ],
    "annotations": [
        {
            "id": 1,
            "image_id": 1,
            "category_id": 0,
            "segmentation": [[10, 20, 30, 20, 30, 40, 10, 40]],
            "bbox": [10, 20, 20, 20]
        },
        {
            "id": 2,
            "image_id": 1,
            "category_id": 1,
            "segmentation": [
                [150, 30, 200, 30, 200, 80, 150, 80],
                [210, 30, 260, 30, 260, 80, 210, 80]
            ],
            "bbox": [150, 30, 110, 50]
        },
        {
            "id": 3,
            "image_id": 2,
            "category_id": 0,
            "segmentation": [[5, 10, 90, 10, 90, 70, 5, 70]],
            "bbox": [5, 10, 85, 60]
        }
    ]
}
```

The `file_name` field can also be an absolute or relative path to an image. One can
optionally specify the `images` directory so that the paths are resolved relatively to
that directory. If it is omitted, the paths are resolved relatively to the annotations
file. Furthermore, the `images` path itself is resolved relatively to the annotations
file.

It is good practice to have the same categories for all splits but in order to guarantee
consistency, we always take them from the train split.

The `segmentation` field contains a list of polygon coordinate lists, each being a flat
sequence of absolute pixel coordinates `[x1, y1, x2, y2, ...]`. Multiple polygon lists
represent disconnected parts of the same object. The optional `bbox` field specifies the
bounding box as `[x, y, width, height]` in absolute pixel coordinates; if omitted it is
derived from the polygon coordinates.

#### Missing Labels

There are two cases in which an image may not have any corresponding labels:

1. There are no polygon masks specified for an image in the annotations file.
1. The annotations file only contains annotations for classes that are in
   `ignore_classes`.

LightlyTrain treats both cases as "negative" samples and includes the images in training
with an empty list of segmentation masks.

If you would like to exclude images without polygon masks from training, you can set the
`skip_if_annotations_missing` argument in the `data` configuration. This only excludes
images without polygon masks (case 1) but still includes case 2 as negative samples.

#### Example

```python
import lightly_train

lightly_train.train_instance_segmentation(
    ...,
    data={
        "format": "coco",
        "train": {
            "annotations": "train_labels.json",
            "images": "train_images/",
        },
        "val": {
            "annotations": "val_labels.json",
            "images": "val_images/",
        },
        "skip_if_annotations_missing": True, # Skip images without polygon masks.
    }
)
```

If in this particular example we specified `file_name` like this in the train annotation
file

```json
{
    "id": 1,
    "file_name": "train_images/image1.jpg"
}
```

we could also omit `images`.

### Image Formats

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

(instance-segmentation-ltdetrv2-model)=

## Model

The [`model`](../settings/train_settings.md#model) argument defines the model used for
instance segmentation training. The following models are available:

The LTDETRv2 ECViT backbones are initialized from
[EdgeCrafter](https://arxiv.org/abs/2603.18739) weights and are under the
[Apache 2.0 license](https://github.com/lightly-ai/lightly-train/blob/main/licences/EDGECRAFTER_LICENSE).
They currently support RGB images only.

```{dropdown} LTDETRv2 ECViT backbones
---
open:
---
- `ltdetrv2-seg-s-coco` (pretrained on COCO)
- `ltdetrv2-seg-m-coco` (pretrained on COCO)
- `ltdetrv2-seg-l-coco` (pretrained on COCO)
- `ltdetrv2-seg-x-coco` (pretrained on COCO)
- `ltdetrv2-seg-s`
- `ltdetrv2-seg-m`
- `ltdetrv2-seg-l`
- `ltdetrv2-seg-x`
```

## Training Settings

See [](train-settings) on how to configure training settings.

(instance-segmentation-ltdetrv2-logging)=

(instance-segmentation-ltdetrv2-mlflow)=

(instance-segmentation-ltdetrv2-tensorboard)=

(instance-segmentation-ltdetrv2-wandb)=

## Logging

See [](train-settings-logging) on how to configure logging.

(instance-segmentation-ltdetrv2-resume-training)=

## Resume Training

See [](train-settings-resume-training) on how to resume training.

(instance-segmentation-ltdetrv2-transform-args)=

## Default Image Transform Arguments

The following are the default image transform arguments. See
[`transform_args`](../settings/train_settings.md#transform_args) and
[](train-settings-transforms) on how to customize transform settings.

`````{dropdown} LTDETRv2 Instance Segmentation Default Transform Arguments
````{dropdown} Train
```{include} ../_auto/ltdetrinstancesegmentationtrain_train_transform_args.md
```
````
````{dropdown} Val
```{include} ../_auto/ltdetrinstancesegmentationtrain_val_transform_args.md
```
````
`````

(instance-segmentation-ltdetrv2-onnx)=

## Exporting a Checkpoint to ONNX

[Open Neural Network Exchange (ONNX)](https://en.wikipedia.org/wiki/Open_Neural_Network_Exchange)
is a standard format for representing machine learning models in a framework independent
manner. In particular, it is useful for deploying our models on edge devices where
PyTorch is not available.

### Requirements

Exporting to ONNX requires some additional packages to be installed. Namely

- PyTorch 2.6 or newer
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

# Export the PyTorch model to ONNX.
model.export_onnx(
    out="out/my_experiment/exported_models/model.onnx",
    # precision="fp16", # Export model with FP16 weights for smaller size and faster inference.
)
```

See {py:meth}`~.LTDETRInstanceSegmentation.export_onnx` for all available options when
exporting to ONNX.

The exported graph has one input, `images`, and three outputs:

- `logits`: Raw pre-sigmoid class scores of shape
  `(batch_size, num_predictions, num_classes)`.
- `boxes`: Normalized `cxcywh` boxes of shape `(batch_size, num_predictions, 4)`
  relative to the model input.
- `mask_logits`: Raw pre-sigmoid masks of shape
  `(batch_size, num_predictions, height / 4, width / 4)` relative to the model input.

Top-k selection, score thresholding, and rescaling to the original image size run
outside the graph. The normalization statistics and class names are stored as ONNX
metadata. The Colab notebook below shows how to run inference with the exported file.

The following notebook shows how to export a model to ONNX in Colab:
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/lightly-ai/lightly-train/blob/main/examples/notebooks/ltdetr_instance_segmentation_export.ipynb)

(instance-segmentation-ltdetrv2-tensorrt)=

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
    # verify=False, # Skip comparing the exported model to the PyTorch model.
)
```

See {py:meth}`~.LTDETRInstanceSegmentation.export_tensorrt` for all available options
when exporting to TensorRT.

You can also learn more about exporting LTDETRv2 to TensorRT using our Colab notebook:
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/lightly-ai/lightly-train/blob/main/examples/notebooks/ltdetr_instance_segmentation_export.ipynb)

(instance-segmentation-ltdetrv2-openvino)=

## Exporting a Checkpoint to OpenVINO

[OpenVINO](https://docs.openvino.ai) runs models on Intel hardware. The export is tested
on CPU.

### Requirements

OpenVINO export requires Python 3.10 or newer and PyTorch 2.6 or newer:

```bash
pip install "lightly-train[openvino]"
```

```python
import lightly_train

# Instantiate the model from a checkpoint.
model = lightly_train.load_model("out/my_experiment/exported_models/exported_best.pt")

# Export to OpenVINO. Writes model.xml and model.bin.
model.export_openvino(
    out="out/my_experiment/exported_models/model.xml",
    # precision="fp16", # Store FP16 weights for a smaller file.
)
```

See {py:meth}`~.LTDETRInstanceSegmentation.export_openvino` for all available options
when exporting to OpenVINO. The inputs and outputs are the same as for ONNX.

See [INT8 Quantization](openvino-int8) for exporting with `precision="int8"`.
