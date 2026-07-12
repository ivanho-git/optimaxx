"""Tests for custom lightweight models."""

import pytest
import torch
import torch.nn as nn

from optimax.models import (
    SimpleMLP,
    SmallCNN,
    ResNetBlock,
    TinyResNet,
    TinyTransformer,
    TinyUNet,
    TinyRNN,
    TinyVAE,
)


class TestSimpleMLP:
    """Test SimpleMLP."""

    def test_forward(self) -> None:
        model = SimpleMLP(in_features=784, hidden=256, out_features=10)
        x = torch.randn(4, 784)
        y = model(x)
        assert y.shape == (4, 10)

    def test_output_range(self) -> None:
        model = SimpleMLP()
        x = torch.randn(2, 784)
        y = model(x)
        assert not torch.isnan(y).any()


class TestSmallCNN:
    """Test SmallCNN."""

    def test_forward(self) -> None:
        model = SmallCNN(in_channels=3, num_classes=10)
        x = torch.randn(2, 3, 32, 32)
        y = model(x)
        assert y.shape == (2, 10)

    def test_single_channel(self) -> None:
        model = SmallCNN(in_channels=1, num_classes=5)
        x = torch.randn(1, 1, 28, 28)
        y = model(x)
        assert y.shape == (1, 5)


class TestResNetBlock:
    """Test ResNetBlock."""

    def test_forward_same_channels(self) -> None:
        block = ResNetBlock(16, 16)
        x = torch.randn(2, 16, 8, 8)
        y = block(x)
        assert y.shape == (2, 16, 8, 8)

    def test_forward_different_channels(self) -> None:
        block = ResNetBlock(16, 32, stride=2)
        x = torch.randn(2, 16, 8, 8)
        y = block(x)
        assert y.shape == (2, 32, 4, 4)

    def test_forward_with_downsample(self) -> None:
        block = ResNetBlock(16, 32, stride=2)
        assert block.downsample is not None


class TestTinyResNet:
    """Test TinyResNet."""

    def test_forward(self) -> None:
        model = TinyResNet(in_channels=3, num_classes=10)
        x = torch.randn(2, 3, 224, 224)
        y = model(x)
        assert y.shape == (2, 10)

    def test_forward_single(self) -> None:
        model = TinyResNet(in_channels=3, num_classes=10)
        x = torch.randn(1, 3, 224, 224)
        y = model(x)
        assert y.shape == (1, 10)

    def test_has_resnet_blocks(self) -> None:
        model = TinyResNet()
        assert hasattr(model, "layer1")
        assert hasattr(model, "layer2")
        assert hasattr(model, "layer3")
        assert hasattr(model, "layer4")


class TestTinyTransformer:
    """Test TinyTransformer."""

    def test_forward(self) -> None:
        model = TinyTransformer(vocab_size=100, d_model=64, nhead=4, num_classes=5)
        x = torch.randint(0, 100, (2, 16))
        y = model(x)
        assert y.shape == (2, 5)

    def test_positional_encoding(self) -> None:
        model = TinyTransformer(vocab_size=100, d_model=64, nhead=4, num_classes=5)
        assert model.pos_encoding.shape[1] == 512  # max_seq_len

    def test_max_seq_len(self) -> None:
        model = TinyTransformer(vocab_size=100, d_model=64, nhead=4, num_classes=5, max_seq_len=128)
        assert model.pos_encoding.shape[1] == 128


class TestTinyUNet:
    """Test TinyUNet."""

    def test_forward(self) -> None:
        model = TinyUNet(in_channels=3, out_channels=1)
        x = torch.randn(2, 3, 64, 64)
        y = model(x)
        assert y.shape == (2, 1, 64, 64)

    def test_different_channels(self) -> None:
        model = TinyUNet(in_channels=1, out_channels=3)
        x = torch.randn(1, 1, 32, 32)
        y = model(x)
        assert y.shape == (1, 3, 32, 32)

    def test_skip_connections(self) -> None:
        model = TinyUNet()
        x = torch.randn(2, 3, 64, 64)
        e1 = model.enc1(x)
        e2 = model.enc2(model.pool1(e1))
        e3 = model.enc3(model.pool2(e2))
        b = model.bottleneck(model.pool3(e3))
        d3 = model.dec3(torch.cat([model.up3(b), e3], dim=1))
        assert d3.shape[0] == 2


class TestTinyRNN:
    """Test TinyRNN."""

    def test_forward(self) -> None:
        model = TinyRNN(input_size=10, hidden_size=32, num_classes=5)
        x = torch.randn(2, 8, 10)
        y = model(x)
        assert y.shape == (2, 5)

    def test_different_sequence_length(self) -> None:
        model = TinyRNN(input_size=10, hidden_size=32, num_classes=5)
        x = torch.randn(1, 20, 10)
        y = model(x)
        assert y.shape == (1, 5)


class TestTinyVAE:
    """Test TinyVAE."""

    def test_forward(self) -> None:
        model = TinyVAE(in_channels=3, latent_dim=16)
        x = torch.randn(2, 3, 64, 64)
        recon, mu, logvar = model(x)
        assert recon.shape == (2, 3, 64, 64)
        assert mu.shape == (2, 16)
        assert logvar.shape == (2, 16)

    def test_encode(self) -> None:
        model = TinyVAE(in_channels=3, latent_dim=16)
        x = torch.randn(2, 3, 64, 64)
        mu, logvar = model.encode(x)
        assert mu.shape == (2, 16)
        assert logvar.shape == (2, 16)

    def test_decode(self) -> None:
        model = TinyVAE(in_channels=3, latent_dim=16)
        z = torch.randn(2, 16)
        recon = model.decode(z)
        assert recon.shape == (2, 3, 64, 64)

    def test_reparameterize(self) -> None:
        model = TinyVAE(in_channels=3, latent_dim=16)
        mu = torch.randn(2, 16)
        logvar = torch.randn(2, 16)
        z = model.reparameterize(mu, logvar)
        assert z.shape == (2, 16)
