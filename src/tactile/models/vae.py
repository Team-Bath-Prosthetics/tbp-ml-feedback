"""Variational Autoencoder (Beta-VAE) for tactile sensor frames."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from tactile.models.autoencoder import Autoencoder

LOGVAR_MIN = -10.0
LOGVAR_MAX = 10.0


class MLPVAE(Autoencoder):
    """Fully-connected Variational Autoencoder for single tactile sensor frames.

    Shares the same encoder trunk and symmetric decoder architecture as
    the standard MLP AE for fair benchmarking,
    splitting into two linear heads (``fc_mu`` and ``fc_logvar``) at the
    bottleneck, one for generating each parameter (mu and sigma) for the distribution of the latent space.

    The constructor, decoder and input handling come from :class:`Autoencoder`.

    Args:
        frame_shape: Spatial dimensions of a single sensor frame. Defaults to
            ``FRAME_SHAPE`` ``(20, 10, 10)``.
        hidden_dims: Sizes of intermediate fully-connected layers in the
            encoder trunk (reversed in the decoder). Defaults to ``(512, 128)``.
        latent_dim: Size of the Gaussian latent bottleneck (``mu`` and ``logvar``).
            Defaults to ``16``.
        adc_max: Maximum raw ADC sensor count used when normalising raw inputs.
            Defaults to ``ADC_MAX`` (4095).
    """

    def _build_encoder(self) -> None:
        """Build the encoder trunk and the two heads that branch off its last layer."""
        if len(self.hidden_dims) == 0:
            raise ValueError(
                f"hidden_dims must be a non-empty sequence of positive ints, got {self.hidden_dims}"
            )

        # Shared encoder trunk: input_dim -> hidden_dims[0] -> ... -> hidden_dims[-1]
        self.encoder_trunk = nn.Sequential(*self._hidden_layers(self.input_dim, self.hidden_dims))

        # Dual heads for posterior mean (mu) and log-variance (logvar)
        self.fc_mu = nn.Linear(self.hidden_dims[-1], self.latent_dim)
        self.fc_logvar = nn.Linear(self.hidden_dims[-1], self.latent_dim)

    def encode_dist(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute posterior parameters ``(mu, logvar)`` of shape ``(*batch_dims, latent_dim)``.

        ``logvar`` is clamped to ``[LOGVAR_MIN, LOGVAR_MAX]`` to prevent
        numerical overflow in ``exp(logvar)``.
        """
        features = self.encoder_trunk(self._flatten_input(x))
        mu = self.fc_mu(features)
        logvar = torch.clamp(self.fc_logvar(features), LOGVAR_MIN, LOGVAR_MAX)
        return mu, logvar

    def reparameterize(
        self,
        mu: torch.Tensor,
        logvar: torch.Tensor,
        sample: bool | None = None,
    ) -> torch.Tensor:
        """Sample ``z = mu + eps * std`` using the reparameterisation trick.

        When ``sample`` is ``False`` (or ``None`` while ``self.training`` is
        ``False``), returns ``mu`` deterministically for jitter-free inference.
        """
        use_sampling = self.training if sample is None else sample
        if not use_sampling:
            return mu
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(
        self,
        x: torch.Tensor,
        *,
        sample: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run a full VAE pass and return ``(recon, mu, logvar)``.

        Args:
            x: Input sensor frame(s) of shape ``(*batch_dims, *frame_shape)``.
            sample: Override stochastic sampling. If ``None``, samples when
                ``self.training`` is ``True`` and uses ``mu`` when ``False``.

        Returns:
            Tuple ``(recon, mu, logvar)`` where ``recon`` has shape
            ``(*batch_dims, *frame_shape)`` in ``[0, 1]``, and ``mu`` / ``logvar``
            have shape ``(*batch_dims, latent_dim)``.
        """
        mu, logvar = self.encode_dist(x)
        z = self.reparameterize(mu, logvar, sample=sample)
        recon = self.decode(z)
        return recon, mu, logvar


def vae_loss(
    recon: torch.Tensor,
    target: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    beta: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute the beta-VAE loss normalised per sensor element.

    Both the MSE reconstruction loss and the analytical KL divergence
    are normalised by the number of sensors per frame D and averaged 
    over the batch.

    Args:
        recon: Reconstructed frames in ``[0, 1]`` of shape ``(B, *frame_shape)``.
        target: Ground-truth normalised frames in ``[0, 1]`` of shape ``(B, *frame_shape)``.
        mu: Posterior mean of shape ``(B, latent_dim)``.
        logvar: Posterior log-variance of shape ``(B, latent_dim)``.
        beta: Weight applied to the normalised KL divergence term.

    Returns:
        Tuple ``(total_loss, recon_loss, kl_loss)`` of scalar tensors.
    """
    recon_loss = F.mse_loss(recon, target, reduction="mean")

    # Analytical KL per sample summed over latent_dim: -0.5 * sum(1 + logvar - mu^2 - exp(logvar))
    kl_per_sample = -0.5 * torch.sum(1.0 + logvar - mu.pow(2) - logvar.exp(), dim=-1)
    # Normalise by number of sensors per frame (D) to match MSE reduction="mean" scale
    n_sensors = max(1, recon[0].numel() if recon.ndim > 1 else recon.numel())
    kl_loss = kl_per_sample.mean() / n_sensors

    total_loss = recon_loss + beta * kl_loss
    return total_loss, recon_loss, kl_loss
