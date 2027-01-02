#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

from lightly_train._models.rfdetr.rfdetr import RFDETRModelWrapper

if TYPE_CHECKING:
    from rfdetr.detr import RFDETRBase

pytestmark = pytest.mark.requires("rfdetr")


@pytest.fixture
def model() -> RFDETRBase:
    from rfdetr.detr import RFDETRBase

    return RFDETRBase()  # type: ignore[no-untyped-call]


@pytest.fixture(scope="module")
def multiscale_model() -> RFDETRBase:
    # Loading RF-DETR is slow, so the multi-scale tests share a single model.
    from rfdetr.detr import RFDETRBase

    return RFDETRBase()  # type: ignore[no-untyped-call]


@pytest.fixture(scope="module")
def multiscale_wrapper(
    multiscale_model: RFDETRBase,
) -> RFDETRModelWrapper:
    # Eval mode disables stochastic layers so that forward passes are deterministic.
    return RFDETRModelWrapper(model=multiscale_model).eval()


class TestRFDETRModelWrapper:
    def test_init(self, model: RFDETRBase) -> None:
        wrapped_model = RFDETRModelWrapper(model=model)

        for name, param in wrapped_model.named_parameters():
            assert param.requires_grad, name

        for name, module in wrapped_model.named_modules():
            assert module.training, name

    def test_feature_dim(self, model: RFDETRBase) -> None:
        wrapped_model = RFDETRModelWrapper(model=model)

        assert wrapped_model.feature_dim() == 384

    # TODO (Lionel, 05/25): remove this test when MPS is supported
    @pytest.mark.skipif(
        torch.backends.mps.is_available(), reason="MPS does not support this test"
    )
    def test_forward_features(self, model: RFDETRBase) -> None:
        device = model.model.device

        wrapped_model = RFDETRModelWrapper(model=model)

        image_size = 224
        expected_dim = wrapped_model.feature_dim()
        x = torch.rand(1, 3, image_size, image_size).to(device=device)
        features = wrapped_model.forward_features(x)["features"]

        assert features.shape == (
            1,
            expected_dim,
            int(image_size // 14),  # we use vit-14 as the backbone
            int(image_size // 14),
        )

    def test_forward_pool(self, model: RFDETRBase) -> None:
        device = model.model.device

        wrapped_model = RFDETRModelWrapper(model=model)

        expected_dim = wrapped_model.feature_dim()
        x = torch.rand(1, expected_dim, 7, 7).to(device=device)
        pool = wrapped_model.forward_pool({"features": x})["pooled_features"]

        assert pool.shape == (1, expected_dim, 1, 1)

    def test_get_model(self, model: RFDETRBase) -> None:
        wrapped_model = RFDETRModelWrapper(model=model)
        model_ = wrapped_model.get_model()
        assert model_ is model

    def test__device(self, model: RFDETRBase) -> None:
        # If this test fails it means the wrapped model doesn't move all required
        # modules to the correct device. This happens if not all required modules
        # are registered as attributes of the class.
        wrapped_model = RFDETRModelWrapper(model=model)
        wrapped_model.to("meta")
        wrapped_model.forward_features(torch.rand(1, 3, 224, 224, device="meta"))


class TestRFDETRModelWrapperMultiscale:
    def test_multiscale_feature_dims(
        self, multiscale_wrapper: RFDETRModelWrapper
    ) -> None:
        assert multiscale_wrapper.multiscale_feature_dims() == [384] * 12

    def test_patch_size(self, multiscale_wrapper: RFDETRModelWrapper) -> None:
        assert multiscale_wrapper.patch_size() == 14

    def test_forward_multiscale_features(
        self, multiscale_wrapper: RFDETRModelWrapper
    ) -> None:
        device = multiscale_wrapper.get_model().model.device
        x = torch.rand(1, 3, 224, 224, device=device)
        features = multiscale_wrapper.forward_multiscale_features(
            x, layer_indices=[0, 5, 11]
        )
        shapes = [feature["features"].shape for feature in features]
        assert shapes == [(1, 384, 16, 16)] * 3

    def test_forward_multiscale_features__order_and_duplicates(
        self, multiscale_wrapper: RFDETRModelWrapper
    ) -> None:
        # Features are returned in the same order as the requested indices and indices
        # can be requested more than once. All layers have the same shape, so compare
        # the feature values against single-layer calls to verify the order.
        device = multiscale_wrapper.get_model().model.device
        x = torch.rand(1, 3, 224, 224, device=device)
        single = {
            index: multiscale_wrapper.forward_multiscale_features(
                x, layer_indices=[index]
            )[0]["features"]
            for index in [0, 5, 11]
        }
        features = multiscale_wrapper.forward_multiscale_features(
            x, layer_indices=[11, 0, 11]
        )
        assert torch.equal(features[0]["features"], single[11])
        assert torch.equal(features[1]["features"], single[0])
        assert torch.equal(features[2]["features"], single[11])

    def test_forward_multiscale_features__no_indices(
        self, multiscale_wrapper: RFDETRModelWrapper
    ) -> None:
        device = multiscale_wrapper.get_model().model.device
        x = torch.rand(1, 3, 224, 224, device=device)
        assert multiscale_wrapper.forward_multiscale_features(x, layer_indices=[]) == []

    @pytest.mark.parametrize("layer_index", [-1, 12])
    def test_forward_multiscale_features__invalid_index(
        self, multiscale_wrapper: RFDETRModelWrapper, layer_index: int
    ) -> None:
        device = multiscale_wrapper.get_model().model.device
        x = torch.rand(1, 3, 224, 224, device=device)
        with pytest.raises(
            ValueError,
            match=f"Layer index {layer_index} is out of range, it must be in ",
        ):
            multiscale_wrapper.forward_multiscale_features(
                x, layer_indices=[layer_index]
            )

    def test_forward_multiscale_features__invalid_input_size(
        self, multiscale_wrapper: RFDETRModelWrapper
    ) -> None:
        device = multiscale_wrapper.get_model().model.device
        x = torch.rand(1, 3, 200, 200, device=device)
        with pytest.raises(
            ValueError,
            match=r"Input spatial dimensions must be divisible by patch_size \* num_windows",
        ):
            multiscale_wrapper.forward_multiscale_features(x, layer_indices=[0])

    def test_forward_multiscale_features__matches_forward_features(
        self, multiscale_wrapper: RFDETRModelWrapper
    ) -> None:
        # forward_features returns the feature map of the last configured DINOv2
        # stage. Stage N is the output after N transformer blocks, which corresponds
        # to layer index N - 1.
        model = multiscale_wrapper.get_model()
        last_stage = model.model_config.out_feature_indexes[-1]
        assert last_stage - 1 < len(multiscale_wrapper.multiscale_feature_dims())
        device = model.model.device
        x = torch.rand(1, 3, 224, 224, device=device)
        last = multiscale_wrapper.forward_multiscale_features(
            x, layer_indices=[last_stage - 1]
        )[0]
        assert torch.equal(
            last["features"], multiscale_wrapper.forward_features(x)["features"]
        )
