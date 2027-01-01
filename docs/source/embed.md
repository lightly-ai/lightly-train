(embed)=

# Embed

Models pretrained with Lightly**Train** can be used to embed images. Load the
[training checkpoint](#train-output) with {meth}`lightly_train.load_model`:

```python
import lightly_train

model = lightly_train.load_model("out/my_experiment/checkpoints/last.ckpt")

# Embed a single image.
prediction = model.predict("image.jpg")
prediction.embedding    # Tensor with shape (D,)

# Embed a batch of images.
predictions = model.predict_batch(["image1.jpg", "image2.jpg"])
```

Images can be passed as paths, URLs, PIL images, or tensors with shape `(C, H, W)`. They
are resized to 224x224 and normalized with the values used for pretraining. Changing the
image size is currently not possible.

Embeddings are L2-normalized to length 1 by default. Set `l2_normalize=False` to get the
original model outputs:

```python
import lightly_train

model = lightly_train.load_model("out/my_experiment/checkpoints/last.ckpt")
prediction = model.predict("image.jpg", l2_normalize=False)
```

```{note}
To use the pretrained model with its original library, such as torchvision, timm, or
Ultralytics, load `out/my_experiment/exported_models/exported_last.pt` with that library.
See {ref}`Export <export>` for examples. This file cannot be loaded with `load_model`.
```

(embed-export-model)=

## Export to ONNX and Other Formats

The loaded model can be exported to ONNX, OpenVINO, TensorRT, MIGraphX, and Core ML:

```python
import lightly_train

model = lightly_train.load_model("out/my_experiment/checkpoints/last.ckpt")

model.export_onnx("model.onnx")
model.export_openvino("model.xml")
model.export_tensorrt("model.trt")
model.export_migraphx("model.mxr")
model.export_coreml("model.mlpackage")
```

The exported model expects images with shape `(B, C, 224, 224)` that are already
normalized and returns `embeddings` with shape `(B, D)`. Resizing, image normalization,
and L2 normalization are not part of the exported model. Normalize the outputs yourself
to get the same embeddings as `model.predict`. The image normalization values are stored
in the metadata of ONNX, OpenVINO, and Core ML models.

Models with a DINOv2 backbone cannot be exported yet. Exports are tested for torchvision
ResNet, DINOv3 ViT, and DINOv3 ConvNeXt backbones. Other backbones might not work.

```{warning}
FP16 exports do not keep any layers in FP32. DINOv3 models can overflow in FP16 and return
wrong values or NaN. The verification during ONNX export runs on CPU and does not detect
this. Compare the embeddings on your target device to an FP32 export before using them.
```

See {py:meth}`~.ImageEmbedding.export_onnx`,
{py:meth}`~.ImageEmbedding.export_openvino`,
{py:meth}`~.ImageEmbedding.export_tensorrt`,
{py:meth}`~.ImageEmbedding.export_migraphx`, and
{py:meth}`~.ImageEmbedding.export_coreml` for all options.

(embed-command)=

## Embed a Dataset to Disk

The `embed` command embeds all images in a directory and saves the embeddings to a file.
Use it for large datasets: it loads images in parallel and supports different image
sizes. An example command looks like this:

````{tab} Python
```python
import lightly_train

if __name__ == "__main__":
    lightly_train.pretrain(
        out="out/my_experiment",
        data="my_data_dir",
        model="torchvision/resnet50",
    )

    lightly_train.embed(
        out="my_embeddings.pth",                            
        data="my_data_dir",                                 
        checkpoint="out/my_experiment/checkpoints/last.ckpt",
        format="torch",
    )
````

````{tab} Command Line
```bash
lightly-train pretrain out="out/my_experiment" data="my_data_dir" model="torchvision/resnet50"
lightly-train embed out=my_embeddings.pth data=my_data_dir checkpoint=out/my_experiment/checkpoints/last.ckpt format=torch
````

The above code example pretrains a model and uses the last training checkpoint to
generate image embeddings from the images in `"my_data_dir"`.

```{tip}
See {meth}`lightly_train.embed` for a complete list of arguments.
```

```{warning}
Embeddings from `embed` and `model.predict` are not interchangeable. `embed` does not
L2-normalize embeddings and resizes images with a different method. Do not mix them, for
example in the same search index.
```

### Out

The `out` argument specifies the output file where the embeddings and corresponding
image filenames are saved. Image filenames are always relative to the `data` directory.
See [format](#embedding-format) for details on how the embeddings are saved.

The embedding dimension is determined by the model used for training. If the `embed_dim`
argument was set during training, the embeddings will have this dimension, otherwise the
default embedding dimension of the model is used.

### Data

The `data` argument specifies the directory with images to embed. The same image formats
as in the [training command](pretrain-data) are supported.

### Checkpoint

The `checkpoint` argument specifies the Lightly**Train** checkpoint to use for
embedding. This is the checkpoint saved to `out/my_experiment/checkpoints/last.ckpt`
after training.

(embedding-format)=

### Format

The `format` argument specifies the format in which the embeddings are saved. The
following formats are supported:

- `csv`: Embeddings are saved as a CSV file with one row per image. The first column
  contains the filename and the remaining columns contain the embedding values. An
  example CSV file looks like this:
  ```text
    filename,embedding_0,embedding_1,embedding_2
    image1.jpg,0.1,0.2,0.3
    image2.jpg,0.4,0.5,0.6
  ```
- `lightly_csv`: Embeddings are saved as a CSV file with one row per image. The CSV file
  is compatible with the
  [Lightly Worker](https://docs.lightly.ai/docs/custom-embeddings). The labels column is
  always set to 0. An example CSV file looks like this:
  ```text
    filenames,embedding_0,embedding_1,embedding_2,labels
    image1.jpg,0.1,0.2,0.3,0
    image2.jpg,0.4,0.5,0.6,0
  ```
- `torch`: The embeddings are saved as dictionary in a torch file with the following
  structure:
  ```python
  from torch import Tensor

  {
      "embeddings": Tensor,    # Embeddings with shape (N, D) where N is the number
                                     # of images and D is the embedding dimension.
      "filenames": list[str],        # List of N filenames corresponding to the embeddings.
  }
  ```
  The embeddings can be loaded with:
  ```python
    import torch

    embeddings = torch.load("my_embeddings.pth")
    embeddings["embeddings"]    # Embeddings
    embeddings["filenames"]     # Image filenames
  ```
