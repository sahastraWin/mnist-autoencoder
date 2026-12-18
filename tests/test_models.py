import math

import numpy as np
import pytest
import tensorflow as tf

from src.config import ExperimentConfig
from src.models.autoencoder.autoencoder import Autoencoder
from src.models.autoencoder.decoder import Decoder
from src.models.autoencoder.encoder import Encoder
from src.models.denoising.denoising_ae import DenoisingAutoencoder
from src.models.denoising.noise import gaussian, masking, salt_and_pepper
from src.models.factory import build_model
from src.models.layers.activations import log_softmax, relu, sigmoid
from src.models.layers.dense import DenseLayer
from src.models.vae.sampling import reparameterize
from src.models.vae.vae import VAE

IMAGES = tf.random.stateless_uniform([6, 784], (1, 2))


def test_the_spread_of_new_weights_is_what_the_formula_says():
    """A truncated normal distribution that is not corrected has only 77% of the variance."""
    weights = DenseLayer(784, 1000, "d").W.numpy()
    assert weights.var() == pytest.approx(2 / 784, rel=0.02)


def test_activations_at_the_extremes():
    x = tf.constant([-1000.0, 0.0, 1000.0])
    with tf.GradientTape() as tape:
        tape.watch(x)
        y = sigmoid(x)
    assert y.numpy().tolist() == [0.0, 0.5, 1.0]
    assert np.isfinite(tape.gradient(y, x).numpy()).all()
    assert relu(x).numpy().tolist() == [0.0, 0.0, 1000.0]
    assert np.exp(log_softmax(tf.constant([[1000.0, 1000.0]])).numpy()) == pytest.approx(0.5)


@pytest.mark.parametrize("latent_dim", [2, 32])
def test_encoder_and_decoder_shapes(latent_dim):
    z = Encoder(latent_dim)(IMAGES)
    assert z.shape == (6, latent_dim)
    assert z.numpy().min() < 0  # nothing cuts the negative half off
    images = Decoder(latent_dim)(z).numpy()
    assert images.shape == (6, 784) and images.min() >= 0 and images.max() <= 1


def test_round_trip_and_size():
    model = Autoencoder(32)
    out = model(IMAGES)
    assert out.reconstruction.shape == IMAGES.shape and out.latent.shape == (6, 32) and out.mu is None
    np.testing.assert_allclose(out.reconstruction, model.reconstruct(IMAGES), rtol=1e-5)
    # 784 x 256 + 256, 256 x 128 + 128, 128 x 32 + 32, and back
    encoder = 784 * 256 + 256 + 256 * 128 + 128 + 128 * 32 + 32
    decoder = 32 * 128 + 128 + 128 * 256 + 256 + 256 * 784 + 784
    assert model.size == encoder + decoder


def test_interpolation_starts_and_ends_at_the_two_images():
    model = Autoencoder(8)
    frames = model.interpolate(IMAGES[:2], IMAGES[2:4], steps=5)
    assert frames.shape == (5, 2, 784)
    np.testing.assert_allclose(frames[0], model.reconstruct(IMAGES[:2]), atol=1e-5)
    np.testing.assert_allclose(frames[-1], model.reconstruct(IMAGES[2:4]), atol=1e-5)


# Noise


def test_gaussian_noise_has_the_asked_spread_and_stays_in_range():
    grey = tf.fill([100, 784], 0.5)
    noisy = gaussian(grey, 0.1).numpy()
    assert noisy.std() == pytest.approx(0.1, rel=0.03) and noisy.mean() == pytest.approx(0.5, abs=0.003)
    strong = gaussian(grey, 0.9).numpy()
    assert strong.min() == 0 and strong.max() == 1


def test_salt_and_pepper_shares():
    out = salt_and_pepper(tf.fill([100, 784], 0.5), 0.2).numpy()
    assert (out == 1).mean() == pytest.approx(0.1, abs=0.01)
    assert (out == 0).mean() == pytest.approx(0.1, abs=0.01)


def test_masking_share():
    out = masking(tf.fill([100, 784], 0.5), 0.3).numpy()
    assert (out == 0).mean() == pytest.approx(0.3, abs=0.01) and set(np.unique(out)) == {0.0, 0.5}


@pytest.mark.parametrize("noise", [gaussian, salt_and_pepper, masking])
def test_noise_is_new_every_time_unless_it_has_a_seed(noise):
    assert (noise(IMAGES, 0.3).numpy() != noise(IMAGES, 0.3).numpy()).any()
    np.testing.assert_array_equal(noise(IMAGES, 0.3, (1, 2)), noise(IMAGES, 0.3, (1, 2)))


def test_the_denoising_model_adds_noise_only_in_training():
    model = DenoisingAutoencoder(8, noise_level=0.3)
    assert (model(IMAGES).seen.numpy() != IMAGES.numpy()).any()
    np.testing.assert_array_equal(model.reconstruct(IMAGES), model.reconstruct(IMAGES))


# VAE


def test_vae_shapes():
    model = VAE(2)
    out = model(IMAGES)
    assert out.mu.shape == out.log_var.shape == out.latent.shape == (6, 2)
    assert model.sample(9).shape == (9, 784)
    np.testing.assert_array_equal(model.encode(IMAGES), model.distribution(IMAGES).mu)


def test_reparameterized_samples_have_the_right_distribution():
    mu, log_var = tf.fill([200_000, 1], 3.0), tf.fill([200_000, 1], math.log(4.0))
    z = reparameterize(mu, log_var).numpy()
    assert z.mean() == pytest.approx(3, abs=0.02) and z.std() == pytest.approx(2, abs=0.02)


def test_gradients_pass_through_the_sample():
    mu, log_var = tf.Variable([[0.5, -1.0]]), tf.Variable([[0.2, 0.4]])
    with tf.GradientTape() as tape:
        z = reparameterize(mu, log_var, seed=(3, 4))
    d_mu, d_log_var = tape.gradient(z, [mu, log_var])
    eps = (z - mu) / tf.exp(0.5 * log_var)
    np.testing.assert_allclose(d_mu, [[1, 1]])
    np.testing.assert_allclose(d_log_var, 0.5 * tf.exp(0.5 * log_var) * eps, rtol=1e-5)


@pytest.mark.parametrize(("kind", "cls"), [("ae", Autoencoder), ("dae", DenoisingAutoencoder), ("vae", VAE)])
def test_factory(kind, cls):
    assert type(build_model(ExperimentConfig(name="x", model_type=kind, latent_dim=4))) is cls
