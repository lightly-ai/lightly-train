(keypoint-detection)=

# Keypoint Detection (NEW)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/lightly-ai/lightly-train/blob/main/examples/notebooks/ltdetr_keypoint_detection.ipynb)

LightlyTrain supports keypoint detection, also known as pose estimation, with
**LTDETRv2**. The model predicts a class, a score, and a fixed set of keypoints for
every instance in an image. Keypoints are not limited to people: you can train on any
set of keypoints, as long as all classes have the same number of keypoints.

(keypoint-detection-benchmark-results)=

## Benchmark Results

The following model checkpoint is fine-tuned on the COCO person keypoints. See
[here](keypoint-detection-train) for how to use it for further fine-tuning.

### COCO

| Implementation | Model                | Val AP<sub>50:95</sub> | Params (M) | Input Size |
| -------------- | -------------------- | :--------------------: | :--------: | :--------: |
| LightlyTrain   | ltdetrv2-pose-s-coco |          68.5          |    10.4    |  640×640   |

Training follows the protocol in the original
[EdgeCrafter](https://arxiv.org/abs/2603.18739) paper. The AP is measured on COCO
val2017 with the official COCO evaluation.

(keypoint-detection-train)=

## Train an LTDETRv2 Keypoint Detection Model

Train a keypoint detection model with the
{py:func}`train_keypoint_detection <lightly_train.train_keypoint_detection>` function.
See [data](#keypoint-detection-data) for how to prepare your dataset.

If you don't have a dataset at hand, download a small ready-to-use example dataset:

```bash
# The images, labels and the config file for this task.
wget https://github.com/lightly-ai/coco128_yolo/releases/download/v0.0.4/keypoint_detection.zip && unzip -q keypoint_detection.zip
```

```python
import lightly_train

if __name__ == "__main__":
    lightly_train.train_keypoint_detection(
        out="out/my_experiment",
        model="ltdetrv2-pose-s-coco",
        data="keypoint_detection/config.yaml",
        steps=100,  # Small number of steps for demonstration, default is 162_656.
        batch_size=4,  # Small batch size for demonstration, default is 32.
    )
```

`data` also accepts a dictionary with the same keys as the YAML file:

```python
import lightly_train

if __name__ == "__main__":
    lightly_train.train_keypoint_detection(
        out="out/my_experiment",
        model="ltdetrv2-pose-s-coco",
        data={
            "format": "yolo",           # either "yolo" or "coco"
            "path": "my_data_dir",      # Root directory of the dataset
            "train": "images/train",    # Training images, relative to "path" (i.e. my_data_dir/images/train)
            "val": "images/val",        # Validation images, relative to "path" (i.e. my_data_dir/images/val)
            "names": {                  # Classes in the dataset
                0: "person",
                # ...
            },
            "kpt_shape": [3, 3],        # Number of keypoints, and values per keypoint (x, y, visibility)
            "flip_idx": [0, 2, 1],      # Index of every keypoint after a horizontal flip
        },
    )
```

The pretrained model can be fine-tuned on datasets with a different number of keypoints.
The layers that depend on the number of keypoints are then initialized from scratch.

During training, the best and last model weights are exported to
`out/my_experiment/exported_models/`, unless disabled in
[`save_checkpoint_args`](settings/train_settings.md#save_checkpoint_args):

- best (highest validation keypoint mAP): `exported_best.pt`
- last: `exported_last.pt`

You can use these weights to continue fine-tuning on another dataset by loading the
weights via the [`model`](settings/train_settings.md#model) argument
(`model="<checkpoint path>"`):

```python
import lightly_train

if __name__ == "__main__":
    lightly_train.train_keypoint_detection(
        out="out/my_experiment",
        model="out/my_experiment/exported_models/exported_best.pt",  # Continue training from the best model
        data={...},
    )
```

(keypoint-detection-inference)=

### Load the Trained Model from Checkpoint and Predict

After the training completes, you can load the best model checkpoint for inference like
this:

```python
import lightly_train

model = lightly_train.load_model("out/my_experiment/exported_models/exported_best.pt")
results = model.predict("image.jpg")
results.labels     # Class labels, tensor of shape (num_instances,)
results.keypoints  # Keypoints in (x, y) absolute pixel coordinates of the original
                   # image. Tensor of shape (num_instances, num_keypoints, 2).
results.scores     # Confidence scores, tensor of shape (num_instances,)
```

Or use the pretrained model directly from LightlyTrain:

```python
import lightly_train

model = lightly_train.load_model("ltdetrv2-pose-s-coco")
results = model.predict("image.jpg")
```

The model predicts neither bounding boxes nor a visibility per keypoint. It always
returns all keypoints of an instance, also if some of them are hidden or outside of the
image.

Use {py:meth}`~.LTDETRKeypointDetection.predict_batch` to run inference on multiple
images at once.

Predictions can be filtered by indexing them with a boolean mask.

```python skip_ruff
confident = results[results.scores > 0.8]   # Keep only high-confidence instances
one_class = results[results.labels == 0]    # Keep only the class with ID 0
confident.num_instances                     # Number of remaining instances
```

### Visualize the Predictions

You can visualize the predicted keypoints like this:

```python skip_ruff
import matplotlib.pyplot as plt
from torchvision.io import read_image
from torchvision.utils import draw_keypoints

# Pairs of keypoints to connect with a line. These are the COCO person keypoints.
skeleton = [
    (15, 13), (13, 11), (16, 14), (14, 12), (11, 12), (5, 11), (6, 12), (5, 6), (5, 7),
    (6, 8), (7, 9), (8, 10), (1, 2), (0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 6),
]

image = read_image("image.jpg")
image_with_keypoints = draw_keypoints(
    image, results.keypoints, connectivity=skeleton, colors="red", radius=3, width=2
)
plt.imshow(image_with_keypoints.permute(1, 2, 0))
```

(keypoint-detection-data)=

## Data

Lightly**Train** supports training keypoint detection models with inputs in either the
[YOLO](#keypoint-detection-data-yolo) pose or [COCO](#keypoint-detection-data-coco)
keypoint format.

We specify the training data with a `data` dictionary:

```python
import lightly_train

lightly_train.train_keypoint_detection(
    ...,
    data={
        "format": ...,           # either "yolo" or "coco"
        "flip_idx": [...],       # optional index of every keypoint after a horizontal flip
        "kpt_oks_sigmas": [...], # optional tolerance per keypoint
        "ignore_classes": [...], # optional list of class IDs that should be skipped during training
         # format specific options
    },
)
```

The `format` key is optional and defaults to `"yolo"` if omitted. Instead of a
dictionary, you can also pass a path to a YAML file containing the same configuration.
Relative paths in YAML-backed configs are resolved relative to the YAML file, while
relative paths in a dictionary are resolved relative to the current working directory.
Training uses the `train` and `val` splits.

(keypoint-detection-data-flip-idx)=

### Horizontal Flips

When an image is flipped horizontally, a left eye becomes a right eye. `flip_idx` lists
for every keypoint the index it has after a flip. For the keypoints
`[nose, left_eye, right_eye]`, `flip_idx` is `[0, 2, 1]`.

```{important}
Horizontal flips are disabled if `flip_idx` is not set. If your keypoints have no left
and right, set `flip_idx` to `[0, 1, 2, ...]` to use flips.
```

(keypoint-detection-data-oks-sigmas)=

### Keypoint Tolerances

The loss and the validation mAP are based on the object keypoint similarity (OKS), which
measures how close the predicted keypoints are to the labels. `kpt_oks_sigmas` contains
one positive value per keypoint. Larger values are more forgiving and make sense for
keypoints that are hard to locate exactly. For example, COCO uses `0.025` for the eyes
and `0.107` for the hips.

By default, the COCO values are used for datasets with 17 keypoints and
`1 / num_keypoints` otherwise. Set the values if your dataset has 17 keypoints that are
not the COCO person keypoints.

(keypoint-detection-data-yolo)=

### YOLO format

For the YOLO format, every image has a corresponding label file with the `.txt`
extension. Each line in the label file represents one instance and contains the class
ID, the bounding box, and the keypoints:

```text
<class> <x_center> <y_center> <width> <height> <x1> <y1> <visibility1> <x2> <y2> <visibility2> ...
```

All coordinates are normalized to `[0, 1]`. An example annotation file for an image with
two instances and three keypoints looks like this:

```text
0 0.450000 0.500000 0.200000 0.600000 0.450000 0.250000 2 0.470000 0.230000 2 0.430000 0.230000 1
0 0.800000 0.550000 0.150000 0.500000 0.800000 0.350000 2 0.810000 0.330000 2 0.000000 0.000000 0
```

`kpt_shape` is the number of keypoints and the number of values per keypoint:

- `[num_keypoints, 3]`: Keypoints are `x y visibility`. The visibility is `0` for not
  labeled, `1` for labeled but not visible, and `2` for labeled and visible.
- `[num_keypoints, 2]`: Keypoints are `x y`. Keypoints with a negative coordinate are
  not labeled.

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
names.

#### Missing Labels

Images without a label file, with an empty label file, or with only instances of classes
in `ignore_classes` are included in training as "negative" samples. Set
`skip_if_label_file_missing` to exclude images without a label file.

#### Example

```python
import lightly_train

lightly_train.train_keypoint_detection(
    ...,
    data={
        "format": "yolo",
        "path": "my_data_dir",
        "train": "images/train",
        "val": "images/val",
        "names": {0: "person"},
        "kpt_shape": [3, 3],
        "flip_idx": [0, 2, 1],
        "skip_if_label_file_missing": True, # Skip images without label files.
    }
)
```

(keypoint-detection-data-coco)=

### COCO format

For the COCO format, every split has a separate annotations JSON file. The structure of
such a file is as follows:

```json
{
    "images": [
        {
            "id": 1,
            "file_name": "image1.jpg",
            "width": 640,
            "height": 480
        }
    ],
    "categories": [
        {
            "id": 1,
            "name": "person",
            "keypoints": ["nose", "left_eye", "right_eye"]
        }
    ],
    "annotations": [
        {
            "id": 1,
            "image_id": 1,
            "category_id": 1,
            "keypoints": [288, 120, 2, 300, 110, 2, 0, 0, 0],
            "bbox": [224, 96, 128, 288],
            "area": 21000
        }
    ]
}
```

- `keypoints` of a category: The keypoint names. They define the number of keypoints.
- `keypoints` of an annotation: The flat list `[x1, y1, visibility1, x2, y2, ...]` with
  absolute pixel coordinates. The visibility has the same meaning as in the
  [YOLO format](#keypoint-detection-data-yolo).
- `bbox`: The bounding box as `[x, y, width, height]` in absolute pixel coordinates. If
  omitted, it is derived from the labeled keypoints.
- `area`: The area of the instance in pixels. If omitted, it is estimated from the
  bounding box.

Annotations with `"iscrowd": 1` are skipped. Set `include_crowd` to `True` to use them
as normal instances.

The `file_name` field can also be an absolute or relative path to an image. One can
optionally specify the `images` directory so that the paths are resolved relatively to
that directory. If it is omitted, the paths are resolved relatively to the annotations
file. Furthermore, the `images` path itself is resolved relatively to the annotations
file.

The categories are always taken from the train split.

#### Missing Labels

Images without annotations, or with only annotations of classes in `ignore_classes`, are
included in training as "negative" samples. Set `skip_if_annotations_missing` to exclude
images without annotations.

#### Example

```python
import lightly_train

lightly_train.train_keypoint_detection(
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
        "flip_idx": [0, 2, 1],
        "skip_if_annotations_missing": True, # Skip images without annotations.
    }
)
```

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

(keypoint-detection-model)=

## Model

The [`model`](settings/train_settings.md#model) argument defines the model used for
keypoint detection training. The following models are available:

The LTDETRv2 ECViT backbones are initialized from
[EdgeCrafter](https://arxiv.org/abs/2603.18739) weights and are under the
[Apache 2.0 license](https://github.com/lightly-ai/lightly-train/blob/main/licences/EDGECRAFTER_LICENSE).
They currently support RGB images only.

```{dropdown} LTDETRv2 ECViT backbones
---
open:
---
- `ltdetrv2-pose-s-coco` (pretrained on COCO)
- `ltdetrv2-pose-s`
- `ltdetrv2-pose-m`
- `ltdetrv2-pose-l`
- `ltdetrv2-pose-x`
```

## Training Settings

See [](train-settings) on how to configure training settings.

(keypoint-detection-logging)=

(keypoint-detection-mlflow)=

(keypoint-detection-tensorboard)=

(keypoint-detection-wandb)=

## Logging

See [](train-settings-logging) on how to configure logging.

(keypoint-detection-resume-training)=

## Resume Training

See [](train-settings-resume-training) on how to resume training.

(keypoint-detection-transform-args)=

## Default Image Transform Arguments

The following are the default image transform arguments. See
[`transform_args`](settings/train_settings.md#transform_args) and
[](train-settings-transforms) on how to customize transform settings.

`````{dropdown} LTDETRv2 Keypoint Detection Default Transform Arguments
````{dropdown} Train
```{include} _auto/ltdetrkeypointdetectiontrain_train_transform_args.md
```
````
````{dropdown} Val
```{include} _auto/ltdetrkeypointdetectiontrain_val_transform_args.md
```
````
`````

(keypoint-detection-onnx)=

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

See {py:meth}`~.LTDETRKeypointDetection.export_onnx` for all available options when
exporting to ONNX.

The exported graph has one input, `images`, and two outputs:

- `logits`: Raw pre-sigmoid class scores of shape
  `(batch_size, num_predictions, num_classes)`.
- `keypoints`: Normalized `(x, y)` keypoints of shape
  `(batch_size, num_predictions, num_keypoints, 2)` relative to the model input.

Top-k selection, score thresholding, and rescaling to the original image size run
outside the graph. The normalization statistics and class names are stored as ONNX
metadata.

(keypoint-detection-tensorrt)=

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

See {py:meth}`~.LTDETRKeypointDetection.export_tensorrt` for all available options when
exporting to TensorRT.

(keypoint-detection-openvino)=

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

See {py:meth}`~.LTDETRKeypointDetection.export_openvino` for all available options when
exporting to OpenVINO. The inputs and outputs are the same as for ONNX.

See [INT8 Quantization](openvino-int8) for exporting with `precision="int8"`.
