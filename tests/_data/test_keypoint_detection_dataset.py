#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Union

import numpy as np
import pytest
import yaml
from pydantic import Field, ValidationError, field_validator
from typing_extensions import Annotated

from lightly_train._commands import data_helpers as command_data_helpers
from lightly_train._configs.config import PydanticConfig
from lightly_train._data import data_helpers
from lightly_train._data.keypoint_detection_dataset import (
    COCOKeypointDetectionDataArgs,
    COCOKeypointDetectionDatasetArgs,
    COCOSplitArgs,
    KeypointDetectionDataset,
    YOLOKeypointDetectionDataArgs,
    YOLOKeypointDetectionDatasetArgs,
)
from lightly_train._task_models.ltdetr_keypoint_detection.transforms import (
    LTDETRKeypointDetectionValTransform,
    LTDETRKeypointDetectionValTransformArgs,
)

from .. import helpers


def _decode(row: Dict[str, str]) -> Dict[str, Any]:
    return {
        "bboxes": json.loads(row["bboxes"]),
        "class_labels": json.loads(row["class_labels"]),
        "keypoints": json.loads(row["keypoints"]),
        "keypoint_visibility": json.loads(row["keypoint_visibility"]),
    }


def _yolo_data_args(tmp_path: Path, **kwargs: Any) -> YOLOKeypointDetectionDataArgs:
    defaults: Dict[str, Any] = {
        "path": tmp_path,
        "train": "images/train",
        "val": "images/val",
        "names": {0: "person"},
        "kpt_shape": [3, 3],
    }
    defaults.update(kwargs)
    return YOLOKeypointDetectionDataArgs(**defaults)


def _coco_data_args(tmp_path: Path, **kwargs: Any) -> COCOKeypointDetectionDataArgs:
    defaults: Dict[str, Any] = {
        "train": COCOSplitArgs(annotations=tmp_path / "train.json", images="train"),
        "val": COCOSplitArgs(annotations=tmp_path / "val.json", images="val"),
    }
    defaults.update(kwargs)
    return COCOKeypointDetectionDataArgs(**defaults)


class TestYOLOKeypointDetectionDataArgs:
    def test_init__kpt_shape_list(self, tmp_path: Path) -> None:
        data_args = _yolo_data_args(tmp_path)
        assert data_args.kpt_shape == (3, 3)

    def test_init__native_keypoint_fields(self, tmp_path: Path) -> None:
        data_args = _yolo_data_args(
            tmp_path,
            flip_idx=[0, 2, 1],
            kpt_names={0: ["a", "b", "c"]},
            kpt_oks_sigmas=[0.1, 0.2, 0.3],
        )
        assert data_args.flip_idx == [0, 2, 1]
        assert data_args.kpt_names == {0: ["a", "b", "c"]}
        assert data_args.kpt_oks_sigmas == [0.1, 0.2, 0.3]

    def test_init__invalid_kpt_shape(self, tmp_path: Path) -> None:
        with pytest.raises(ValidationError, match="to be 2 for"):
            _yolo_data_args(tmp_path, kpt_shape=[3, 4])

    def test_init__invalid_flip_idx(self, tmp_path: Path) -> None:
        with pytest.raises(ValidationError, match="flip_idx"):
            _yolo_data_args(tmp_path, flip_idx=[0, 0, 2])

    def test_init__invalid_kpt_names(self, tmp_path: Path) -> None:
        with pytest.raises(ValidationError, match="kpt_names"):
            _yolo_data_args(tmp_path, kpt_names={0: ["a", "b"]})

    def test_init__invalid_kpt_oks_sigmas(self, tmp_path: Path) -> None:
        with pytest.raises(ValidationError, match="kpt_oks_sigmas"):
            _yolo_data_args(tmp_path, kpt_oks_sigmas=[0.1, 0.2])

    def test_get_train_args(self, tmp_path: Path) -> None:
        helpers.create_yolo_keypoint_detection_dataset(tmp_path, split_first=False)
        dataset_args = _yolo_data_args(tmp_path).get_train_args()
        assert dataset_args.num_keypoints == 3
        assert dataset_args.num_dims == 3
        assert dataset_args.image_dir == tmp_path / "images" / "train"

    def test_resolve_data_paths__relative_to_data_config_file(
        self, tmp_path: Path
    ) -> None:
        data_args = _yolo_data_args(tmp_path, path="dataset")
        data_args.data_config_file = tmp_path / "configs" / "data.yaml"
        data_helpers.resolve_data_paths(data_args)
        assert data_args.path == (tmp_path / "configs" / "dataset").resolve()

    def test_train_data_mmap_hash__num_dims(self, tmp_path: Path) -> None:
        hash_2d = _yolo_data_args(tmp_path, kpt_shape=[3, 2]).train_data_mmap_hash()
        hash_3d = _yolo_data_args(tmp_path, kpt_shape=[3, 3]).train_data_mmap_hash()
        assert hash_2d != hash_3d

    def test_train_data_mmap_hash__keypoint_metadata(self, tmp_path: Path) -> None:
        before = _yolo_data_args(tmp_path).train_data_mmap_hash()
        after = _yolo_data_args(
            tmp_path, kpt_oks_sigmas=[0.1, 0.2, 0.3]
        ).train_data_mmap_hash()
        assert before != after


class TestYOLOKeypointDetectionDatasetArgs:
    def test_list_image_info(self, tmp_path: Path) -> None:
        helpers.create_yolo_keypoint_detection_dataset(tmp_path, split_first=False)
        rows = [
            _decode(row)
            for row in _yolo_data_args(tmp_path).get_train_args().list_image_info()
        ]
        assert len(rows) == 2
        assert rows[0]["class_labels"] == [0]
        assert rows[0]["keypoint_visibility"] == [[2, 1, 0]]

    def test_list_image_info__num_dims_2(self, tmp_path: Path) -> None:
        helpers.create_yolo_keypoint_detection_dataset(
            tmp_path, split_first=False, num_dims=2
        )
        rows = [
            _decode(row)
            for row in _yolo_data_args(tmp_path, kpt_shape=[3, 2])
            .get_train_args()
            .list_image_info()
        ]
        assert rows[0]["keypoint_visibility"] == [[2, 2, 2]]

    def test_list_image_info__skip_if_label_file_missing(self, tmp_path: Path) -> None:
        helpers.create_yolo_keypoint_detection_dataset(
            tmp_path, split_first=False, missing_label_indices=[0]
        )
        rows = list(
            _yolo_data_args(tmp_path, skip_if_label_file_missing=True)
            .get_train_args()
            .list_image_info()
        )
        assert len(rows) == 1

    def test_list_image_info__ignore_classes(self, tmp_path: Path) -> None:
        helpers.create_yolo_keypoint_detection_dataset(tmp_path, split_first=False)
        label_path = tmp_path / "labels" / "train" / "0.txt"
        label_path.write_text("1 " + label_path.read_text().split(" ", 1)[1])
        rows = [
            _decode(row)
            for row in _yolo_data_args(
                tmp_path, names={0: "a", 1: "b"}, ignore_classes={1}
            )
            .get_train_args()
            .list_image_info()
        ]
        assert sorted(len(row["class_labels"]) for row in rows) == [0, 1]

    def test_list_image_info__degenerate_bbox_from_keypoints(
        self, tmp_path: Path
    ) -> None:
        helpers.create_yolo_keypoint_detection_dataset(
            tmp_path, split_first=False, num_files=1
        )
        label_path = tmp_path / "labels" / "train" / "0.txt"
        label_path.write_text("0 0.5 0.5 0 0 0.2 0.4 2 0.6 0.8 2 0 0 0\n")
        rows = [
            _decode(row)
            for row in _yolo_data_args(tmp_path).get_train_args().list_image_info()
        ]
        assert rows[0]["bboxes"] == [pytest.approx([0.4, 0.6, 0.4, 0.4])]

    def test_list_image_info__degenerate_bbox_dropped(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        helpers.create_yolo_keypoint_detection_dataset(
            tmp_path, split_first=False, num_files=1
        )
        label_path = tmp_path / "labels" / "train" / "0.txt"
        label_path.write_text("0 0.5 0.5 0 0 0.2 0.4 2 0 0 0 0 0 0\n")
        rows = [
            _decode(row)
            for row in _yolo_data_args(tmp_path).get_train_args().list_image_info()
        ]
        assert rows[0]["bboxes"] == []
        assert rows[0]["class_labels"] == []
        assert "Dropped 1 instances" in caplog.text


class TestCOCOKeypointDetectionDataArgs:
    def test_oks_sigmas(self, tmp_path: Path) -> None:
        helpers.create_coco_keypoint_detection_dataset(tmp_path, num_keypoints=2)
        assert _coco_data_args(tmp_path).oks_sigmas == [0.5, 0.5]
        data_args = _coco_data_args(tmp_path, kpt_oks_sigmas=[0.1, 0.2])
        assert data_args.oks_sigmas == [0.1, 0.2]

    @pytest.mark.parametrize(
        "kwargs, match",
        [
            ({"flip_idx": [0, 1]}, "'flip_idx'"),
            ({"kpt_oks_sigmas": [0.1, 0.2]}, "'kpt_oks_sigmas'"),
        ],
    )
    def test_get_train_args__invalid_keypoint_config(
        self, tmp_path: Path, kwargs: dict[str, Any], match: str
    ) -> None:
        helpers.create_coco_keypoint_detection_dataset(tmp_path, num_keypoints=3)
        with pytest.raises(ValueError, match=match):
            _coco_data_args(tmp_path, **kwargs).get_train_args()

    def test_get_train_args(self, tmp_path: Path) -> None:
        helpers.create_coco_keypoint_detection_dataset(tmp_path)
        dataset_args = _coco_data_args(tmp_path).get_train_args()
        assert dataset_args.num_keypoints == 3
        assert dataset_args.data_dir == Path("train")

    def test_resolve_data_paths__relative_to_data_config_file(
        self, tmp_path: Path
    ) -> None:
        data_args = _coco_data_args(
            tmp_path,
            train=COCOSplitArgs(annotations="annotations/train.json", images="train"),
            val=COCOSplitArgs(annotations="annotations/val.json", images="val"),
        )
        data_args.data_config_file = tmp_path / "configs" / "data.yaml"
        data_helpers.resolve_data_paths(data_args)
        assert (
            data_args.train.annotations
            == (tmp_path / "configs" / "annotations/train.json").resolve()
        )

    def test_train_data_mmap_hash__deterministic(self, tmp_path: Path) -> None:
        helpers.create_coco_keypoint_detection_dataset(tmp_path)
        data_args = _coco_data_args(tmp_path)
        assert data_args.train_data_mmap_hash() == data_args.train_data_mmap_hash()


class TestCOCOKeypointDetectionDatasetArgs:
    def test_list_image_info__areas(self, tmp_path: Path) -> None:
        annotation = {
            "category_id": 0,
            "bbox": [0, 0, 64, 32],
            "keypoints": [10, 10, 2] * 3,
        }
        helpers.create_coco_keypoint_detection_dataset(
            tmp_path,
            annotations_per_image=[[annotation, {**annotation, "area": 1024}], []],
        )
        row = next(iter(_coco_data_args(tmp_path).get_train_args().list_image_info()))
        # The area of the first annotation is estimated from the bbox.
        assert json.loads(row["areas"]) == pytest.approx([0.53 / 8, 1 / 16])

    def test_list_image_info(self, tmp_path: Path) -> None:
        helpers.create_coco_keypoint_detection_dataset(tmp_path)
        rows = [
            _decode(row)
            for row in _coco_data_args(tmp_path).get_train_args().list_image_info()
        ]
        assert len(rows) == 2
        assert rows[0]["bboxes"] == [[0.1953125, 0.234375, 0.234375, 0.3125]]

    def test_list_image_info__ignored_category_with_different_keypoints(
        self, tmp_path: Path
    ) -> None:
        helpers.create_coco_keypoint_detection_dataset(
            tmp_path,
            classes={0: "person", 1: "animal"},
            keypoint_names={0: ["a", "b", "c"], 1: ["x", "y"]},
        )
        for split in ("train", "val"):
            labels_path = tmp_path / f"{split}.json"
            labels = json.loads(labels_path.read_text())
            labels["annotations"].append(
                {
                    "id": 100,
                    "image_id": 0,
                    "category_id": 1,
                    "bbox": [10, 10, 30, 40],
                    "keypoints": [10, 10, 2, 20, 20, 2],
                }
            )
            labels_path.write_text(json.dumps(labels))

        rows = [
            _decode(row)
            for row in _coco_data_args(tmp_path, ignore_classes={1})
            .get_train_args()
            .list_image_info()
        ]
        assert rows[0]["class_labels"] == [0]

    @pytest.mark.parametrize("visibility", [1.9, 3, None, "abc"])
    def test_list_image_info__invalid_visibility(
        self, tmp_path: Path, visibility: Any
    ) -> None:
        # 1.9 must not be truncated to the valid flag 1.
        helpers.create_coco_keypoint_detection_dataset(
            tmp_path,
            annotations_per_image=[
                [
                    {
                        "category_id": 0,
                        "bbox": [10, 10, 30, 40],
                        "keypoints": [10, 10, 2, 20, 20, visibility, 30, 30, 2],
                    }
                ]
            ]
            * 2,
        )
        with pytest.raises(ValueError, match="visibility to be one of"):
            list(_coco_data_args(tmp_path).get_train_args().list_image_info())

    def test_list_image_info__degenerate_bbox_from_keypoints(
        self, tmp_path: Path
    ) -> None:
        helpers.create_coco_keypoint_detection_dataset(
            tmp_path,
            num_files=1,
            annotations_per_image=[
                [
                    {
                        "category_id": 0,
                        "bbox": [10, 10, 0, 0],
                        "keypoints": [10, 10, 2, 20, 20, 2, 0, 0, 0],
                    }
                ]
            ],
        )
        rows = [
            _decode(row)
            for row in _coco_data_args(tmp_path).get_train_args().list_image_info()
        ]
        assert rows[0]["bboxes"] == [
            pytest.approx([15 / 128, 15 / 128, 10 / 128, 10 / 128])
        ]

    def test_list_image_info__degenerate_bbox_dropped(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        helpers.create_coco_keypoint_detection_dataset(
            tmp_path,
            num_files=1,
            annotations_per_image=[
                [
                    {
                        "category_id": 0,
                        "bbox": [10, 10, 0, 0],
                        "keypoints": [10, 10, 2, 0, 0, 0, 0, 0, 0],
                    }
                ]
            ],
        )
        rows = [
            _decode(row)
            for row in _coco_data_args(tmp_path).get_train_args().list_image_info()
        ]
        assert rows[0]["bboxes"] == []
        assert rows[0]["class_labels"] == []
        assert "Dropped 1 instances" in caplog.text

    def test_list_image_info__skip_if_annotations_missing(self, tmp_path: Path) -> None:
        helpers.create_coco_keypoint_detection_dataset(tmp_path)
        labels_path = tmp_path / "train.json"
        labels = json.loads(labels_path.read_text())
        labels["annotations"] = []
        labels_path.write_text(json.dumps(labels))
        assert (
            list(
                _coco_data_args(tmp_path, skip_if_annotations_missing=True)
                .get_train_args()
                .list_image_info()
            )
            == []
        )


class _KeypointDetectionDataConfig(PydanticConfig):
    data: Annotated[
        Union[YOLOKeypointDetectionDataArgs, COCOKeypointDetectionDataArgs],
        Field(discriminator="format"),
    ]

    @field_validator("data", mode="before")
    @classmethod
    def load_yaml_if_path(cls, v: Any) -> Any:
        data_dict = command_data_helpers.load_data_yaml_if_path(
            v, cls.model_fields["data"].annotation
        )
        return command_data_helpers.set_default_data_format(data_dict, default="yolo")


class TestKeypointDetectionDataConfig:
    def test_model_validate__yolo_yaml(self, tmp_path: Path) -> None:
        data_yaml = tmp_path / "data.yaml"
        data_yaml.write_text(
            yaml.safe_dump(
                {
                    "path": ".",
                    "train": "images/train",
                    "val": "images/val",
                    "kpt_shape": [3, 3],
                    "kpt_oks_sigmas": [0.1, 0.2, 0.3],
                    "names": {0: "person"},
                }
            )
        )
        config = _KeypointDetectionDataConfig.model_validate({"data": data_yaml})
        assert isinstance(config.data, YOLOKeypointDetectionDataArgs)
        assert config.data.kpt_shape == (3, 3)
        assert config.data.kpt_oks_sigmas == [0.1, 0.2, 0.3]


class TestKeypointDetectionDataset:
    @pytest.mark.parametrize("data_format", ["yolo", "coco"])
    def test___getitem__(self, tmp_path: Path, data_format: str) -> None:
        dataset_args: (
            YOLOKeypointDetectionDatasetArgs | COCOKeypointDetectionDatasetArgs
        )
        if data_format == "yolo":
            helpers.create_yolo_keypoint_detection_dataset(tmp_path, split_first=False)
            dataset_args = _yolo_data_args(tmp_path).get_train_args()
        else:
            helpers.create_coco_keypoint_detection_dataset(tmp_path)
            dataset_args = _coco_data_args(tmp_path).get_train_args()
        image_info = list(dataset_args.list_image_info())
        transform_args = LTDETRKeypointDetectionValTransformArgs()
        transform_args.resolve_auto(model_init_args={"image_size": (64, 64)})
        dataset = KeypointDetectionDataset(
            dataset_args=dataset_args,
            image_info=image_info,
            transform=LTDETRKeypointDetectionValTransform(transform_args),
        )

        item = dataset[0]

        assert item["image"].shape == (64, 64, 3)
        assert item["original_size"] == (128, 128)
        assert item["classes"].tolist() == [0]
        np.testing.assert_allclose(
            item["bboxes"], json.loads(image_info[0]["bboxes"]), atol=1e-6
        )
        np.testing.assert_allclose(
            item["keypoints"], json.loads(image_info[0]["keypoints"]), atol=1e-6
        )
        assert item["keypoint_visibility"].tolist() == [[2, 1, 0]]
        np.testing.assert_allclose(
            item["areas"], json.loads(image_info[0]["areas"]), rtol=1e-5
        )
