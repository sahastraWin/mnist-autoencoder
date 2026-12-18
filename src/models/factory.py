"""Builds the model that a config describes."""

from __future__ import annotations

from src.config import ExperimentConfig
from src.models.autoencoder.autoencoder import Autoencoder
from src.models.denoising.denoising_ae import DenoisingAutoencoder
from src.models.vae.vae import VAE


def build_model(config: ExperimentConfig) -> Autoencoder:
    if config.model_type == "vae":
        return VAE(config.latent_dim, config.hidden_units)
    if config.model_type == "dae":
        return DenoisingAutoencoder(config.latent_dim, config.hidden_units, config.noise, config.noise_level)
    return Autoencoder(config.latent_dim, config.hidden_units)
