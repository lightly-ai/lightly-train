#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

from pathlib import Path

import pytest
import torch

import lightly_train
from lightly_train._checkpoint import Checkpoint
from lightly_train._models import package_helpers
from lightly_train._models.embedding_model import EmbeddingModel
from lightly_train._task_models.image_embedding.task_model import ImageEmbedding

from ... import helpers


class TestImageEmbedding:
    @pytest.mark.parametrize("embed_dim, expected_dim", [(None, 512), (16, 16)])
    def test_forward__matches_embedding_model(
        self, embed_dim: int | None, expected_dim: int
    ) -> None:
        model = _get_model("torchvision/resnet18", embed_dim=embed_dim)
        images = torch.rand(2, 3, 224, 224)
        with torch.no_grad():
            embeddings = model(images).embeddings
            expected = model.embedding_model(images).flatten(start_dim=1)
        assert model.embed_dim == expected_dim
        assert embeddings.shape == (2, expected_dim)
        torch.testing.assert_close(embeddings, expected)

    @pytest.mark.parametrize("l2_normalize", [False, True])
    def test_predict__matches_predict_batch(self, l2_normalize: bool) -> None:
        model = _get_model("torchvision/resnet18")
        images = [torch.rand(3, 50, 80), torch.rand(3, 300, 200)]
        batch = model.predict_batch(images, l2_normalize=l2_normalize)
        assert len(batch) == 2
        for image, prediction in zip(images, batch):
            single = model.predict(image, l2_normalize=l2_normalize)
            assert single.embedding.shape == (512,)
            torch.testing.assert_close(
                single.embedding, prediction.embedding, atol=1e-4, rtol=1e-4
            )
            is_unit_norm = abs(single.embedding.norm().item() - 1) < 1e-4
            assert is_unit_norm == l2_normalize

    def test_predict__l2_normalizes_by_default(self) -> None:
        model = _get_model("torchvision/resnet18")
        image = torch.rand(3, 32, 32)
        torch.testing.assert_close(
            model.predict(image).embedding,
            model.predict(image, l2_normalize=True).embedding,
        )

    def test_predict__multi_channel(self) -> None:
        model = _get_model("dinov3/vitt16", num_channels=4)
        assert model.predict(torch.rand(4, 32, 32)).embedding.shape == (192,)
        with pytest.raises(ValueError, match="Image has 3 channels"):
            model.predict(torch.rand(3, 32, 32))

    def test_predict__sets_eval_mode(self) -> None:
        model = _get_model("torchvision/resnet18")
        model.train()
        model.predict(torch.rand(3, 32, 32))
        assert not model.training


def test_load_model__after_pretrain(tmp_path: Path) -> None:
    out = tmp_path / "out"
    data = tmp_path / "data"
    helpers.create_images(image_dir=data, files=4)
    lightly_train.pretrain(
        out=out,
        data=data,
        model="torchvision/resnet18",
        method="simclr",
        embed_dim=8,
        batch_size=4,
        num_workers=0,
        epochs=1,
        accelerator="cpu",
        transform_args={"normalize": {"mean": (0.1, 0.2, 0.3), "std": (0.4, 0.5, 0.6)}},
    )
    checkpoint_path = out / "checkpoints" / "last.ckpt"

    model = lightly_train.load_model(checkpoint_path, device="cpu")

    assert isinstance(model, ImageEmbedding)
    assert not model.training
    assert model.image_normalize == {"mean": (0.1, 0.2, 0.3), "std": (0.4, 0.5, 0.6)}
    expected = Checkpoint.from_path(
        checkpoint_path
    ).lightly_train.models.embedding_model.state_dict()
    actual = model.embedding_model.state_dict()
    assert actual.keys() == expected.keys()
    for name in expected:
        torch.testing.assert_close(actual[name], expected[name])
    assert model.predict(data / "0.png").embedding.shape == (8,)

    with pytest.raises(ValueError, match="last.ckpt"):
        lightly_train.load_model(out / "exported_models" / "exported_last.pt")


def _get_model(
    model: str, embed_dim: int | None = None, num_channels: int = 3
) -> ImageEmbedding:
    wrapped_model = package_helpers.get_wrapped_model(
        model=model, num_input_channels=num_channels, load_weights=False
    )
    return ImageEmbedding(
        embedding_model=EmbeddingModel(wrapped_model, embed_dim=embed_dim),
        image_normalize={"mean": (0.5,) * num_channels, "std": (0.5,) * num_channels},
    ).eval()
