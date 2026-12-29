"""Unit tests for the Autoencoder parent class shared by the MLP AE and the VAE."""

import pytest

torch = pytest.importorskip("torch")

from tactile.models import MLPVAE, Autoencoder, MLPAutoencoder

DECODER_KEYS = [
    "decoder.0.weight", "decoder.0.bias",
    "decoder.2.weight", "decoder.2.bias",
    "decoder.4.weight", "decoder.4.bias",
]


@pytest.mark.parametrize("model_class", [MLPAutoencoder, MLPVAE])
def test_models_inherit_from_autoencoder(model_class):
    assert issubclass(model_class, Autoencoder)


def test_parent_cannot_be_used_on_its_own():
    with pytest.raises(NotImplementedError, match="_build_encoder"):
        Autoencoder()


# Saved checkpoints are matched to layers by these names, so renaming one breaks old files.
@pytest.mark.parametrize(
    "model_class, encoder_keys",
    [
        (
            MLPAutoencoder,
            [
                "encoder.0.weight", "encoder.0.bias",
                "encoder.2.weight", "encoder.2.bias",
                "encoder.4.weight", "encoder.4.bias",
            ],
        ),
        (
            MLPVAE,
            [
                "encoder_trunk.0.weight", "encoder_trunk.0.bias",
                "encoder_trunk.2.weight", "encoder_trunk.2.bias",
                "fc_mu.weight", "fc_mu.bias",
                "fc_logvar.weight", "fc_logvar.bias",
            ],
        ),
    ],
)
def test_checkpoint_parameter_names(model_class, encoder_keys):
    model = model_class(frame_shape=(2, 3, 3), hidden_dims=(8, 4), latent_dim=2)
    # Comparing lists also checks the order the layers are built in (encoder first)
    assert list(model.state_dict()) == encoder_keys + DECODER_KEYS


@pytest.mark.parametrize("model_class", [MLPAutoencoder, MLPVAE])
@pytest.mark.parametrize(
    "setting, bad_value", [("frame_shape", ()), ("latent_dim", 0), ("hidden_dims", (8, 0))]
)
def test_invalid_settings_raise(model_class, setting, bad_value):
    with pytest.raises(ValueError, match=setting):
        model_class(**{setting: bad_value})


def test_only_the_vae_needs_a_hidden_layer():
    model = MLPAutoencoder(frame_shape=(2, 3, 3), hidden_dims=(), latent_dim=2)
    assert model(torch.rand(4, 2, 3, 3)).shape == (4, 2, 3, 3)

    with pytest.raises(ValueError, match="non-empty"):
        MLPVAE(frame_shape=(2, 3, 3), hidden_dims=(), latent_dim=2)
