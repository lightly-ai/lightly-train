(lightly-train)=

# lightly_train

Documentation of the public API of the `lightly_train` package.

## Functions

```{eval-rst}

.. automodule:: lightly_train
    :members: benchmark_object_detection, embed, export, export_onnx, list_methods, list_models, load_model, pretrain, train, train_image_classification, train_instance_segmentation, train_keypoint_detection, train_object_detection, train_oriented_object_detection, train_panoptic_segmentation, train_semantic_segmentation

```

## Models

```{eval-rst}

.. autoclass:: lightly_train._task_models.image_classification.task_model.ImageClassification
    :members: export_onnx, export_tensorrt, predict
    :exclude-members: __init__, __new__

.. autoclass:: lightly_train._task_models.image_embedding.task_model.ImageEmbedding
    :members: export_coreml, export_migraphx, export_onnx, export_openvino, export_tensorrt, predict, predict_batch
    :exclude-members: __init__, __new__

.. autoclass:: lightly_train._task_models.dinov2_eomt_instance_segmentation.task_model.DINOv2EoMTInstanceSegmentation
    :members: export_onnx, export_tensorrt, predict, predict_sahi
    :exclude-members: __init__, __new__

.. autoclass:: lightly_train._task_models.dinov3_eomt_instance_segmentation.task_model.DINOv3EoMTInstanceSegmentation
    :members: export_onnx, export_tensorrt, predict, predict_sahi
    :exclude-members: __init__, __new__

.. autoclass:: lightly_train._task_models.ltdetr_instance_segmentation.task_model.LTDETRInstanceSegmentation
    :members: export_coreml, export_migraphx, export_onnx, export_openvino, export_tensorrt, predict, predict_batch, predict_sahi, predict_sahi_batch
    :exclude-members: __init__, __new__

.. autoclass:: lightly_train._task_models.ltdetr_keypoint_detection.task_model.LTDETRKeypointDetection
    :members: export_coreml, export_migraphx, export_onnx, export_openvino, export_tensorrt, predict, predict_batch
    :exclude-members: __init__, __new__

.. autoclass:: lightly_train._task_models.ltdetr_object_detection.task_model.LTDETRObjectDetection
    :members: export_coreml, export_onnx, export_migraphx, export_openvino, export_tensorrt, predict, predict_batch, predict_sahi, predict_sahi_batch
    :exclude-members: __init__, __new__

.. autoclass:: lightly_train._task_models.ltdetr_oriented_object_detection.task_model.LTDETROrientedObjectDetection
    :members: export_coreml, export_onnx, export_migraphx, export_openvino, export_tensorrt, predict, predict_batch
    :exclude-members: __init__, __new__

.. autoclass:: lightly_train._task_models.picodet_object_detection.task_model.PicoDetObjectDetection
    :members: export_coreml, export_onnx, export_openvino, export_tensorrt, predict, predict_batch, predict_sahi, predict_sahi_batch
    :exclude-members: __init__, __new__

.. autoclass:: lightly_train._task_models.dinov2_eomt_panoptic_segmentation.task_model.DINOv2EoMTPanopticSegmentation
    :members: export_onnx, export_tensorrt, predict
    :exclude-members: __init__, __new__

.. autoclass:: lightly_train._task_models.dinov3_eomt_panoptic_segmentation.task_model.DINOv3EoMTPanopticSegmentation
    :members: export_onnx, export_tensorrt, predict
    :exclude-members: __init__, __new__

.. autoclass:: lightly_train._task_models.dinov2_eomt_semantic_segmentation.task_model.DINOv2EoMTSemanticSegmentation
    :members: export_onnx, export_tensorrt, predict
    :exclude-members: __init__, __new__

.. autoclass:: lightly_train._task_models.dinov3_eomt_semantic_segmentation.task_model.DINOv3EoMTSemanticSegmentation
    :members: export_onnx, export_tensorrt, predict
    :exclude-members: __init__, __new__

.. autoclass:: lightly_train._task_models.depth_estimation.task_model.DepthAnythingDepthEstimation
    :members: predict, predict_batch, export_onnx, export_tensorrt
    :exclude-members: __init__, __new__

```
