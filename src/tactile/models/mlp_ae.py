"""Basic fully-connected (MLP) autoencoder for tactile sensor frames."""

import torch
import torch.nn as nn

from tactile.models.autoencoder import Autoencoder


class MLPAutoencoder(Autoencoder):
    """Fully-connected MLP autoencoder for single tactile sensor frames.

    By default, the first encoder layer takes a flattened frame of shape
    ``FRAME_SHAPE`` ``(20, 10, 10)`` -> ``2000`` sensor values, compresses it
    through ``hidden_dims`` into a ``latent_dim`` bottleneck, and symmetrically
    decodes it back to ``(20, 10, 10)`` in ``[0, 1]``.

    The constructor, decoder and input handling come from :class:`Autoencoder`.

    Args:
        frame_shape: Spatial dimensions of a single sensor frame. Defaults to
            ``FRAME_SHAPE`` ``(20, 10, 10)``.
        hidden_dims: Sizes of intermediate fully-connected layers in the
            encoder (reversed in the decoder).
        latent_dim: Size of the bottleneck representation.
        adc_max: Maximum raw ADC sensor value used when normalising raw inputs.
            Defaults to ``ADC_MAX`` (4095).
    """

    def _build_encoder(self) -> None:
        """Build the encoder: input_dim -> hidden_dims[0] -> ... -> latent_dim."""
        encoder_layers = self._hidden_layers(self.input_dim, self.hidden_dims)
        last_dim = self.hidden_dims[-1] if self.hidden_dims else self.input_dim
        encoder_layers.append(nn.Linear(last_dim, self.latent_dim))
        self.encoder = nn.Sequential(*encoder_layers)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode sensor frame(s) ``(*batch_dims, *frame_shape)`` into ``(*batch_dims, latent_dim)``."""
        return self.encoder(self._flatten_input(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Reconstruct input sensor frame(s), returning normalised predictions in [0, 1]."""
        z = self.encode(x)
        return self.decode(z)

