import math

import numpy as np
import pytest
import tensorflow as tf

from src.models.autoencoder.autoencoder import Autoencoder
from src.models.latent import code_source, draw_codes, fit_plane, kl_by_dimension
from src.models.losses import bce_per_image, kl_per_dimension, mse_per_image, total_loss
from src.models.metrics import frechet_distance, knn_accuracy, psnr, quality, ssim, ssim_map
from src.models.optimizers import Adam
from src.models.trainer import Trainer, TrainingDiverged
from src.models.vae.vae import VAE
from tests.conftest import make_split

IMAGES = tf.random.stateless_uniform([6, 784], (1, 2))


def test_bce_is_the_definition():
    x, p = np.array([[0.0, 1.0, 0.3]]), np.array([[0.2, 0.7, 0.6]])
    by_hand = -(x * np.log(p) + (1 - x) * np.log(1 - p)).sum()
    logits = tf.constant(np.log(p / (1 - p)), tf.float32)
    assert bce_per_image(tf.constant(x, tf.float32), logits).numpy()[0] == pytest.approx(by_hand, rel=1e-5)


def test_a_pixel_that_is_completely_wrong_still_teaches():
    """With p clipped to 1e-7 the loss stopped at 16 and the gradient was exactly zero."""
    z = tf.Variable([[40.0]])
    with tf.GradientTape() as tape:
        loss = bce_per_image(tf.constant([[0.0]]), z)
    assert loss.numpy()[0] == pytest.approx(40.0)
    assert tape.gradient(loss, z).numpy()[0, 0] == pytest.approx(1.0)


def test_pixels_are_added_and_images_averaged():
    model = Autoencoder(4)
    one, two = total_loss(IMAGES[:1], model(IMAGES[:1])), total_loss(IMAGES[1:2], model(IMAGES[1:2]))
    both = total_loss(IMAGES[:2], model(IMAGES[:2]))
    assert float(both.total) == pytest.approx((float(one.total) + float(two.total)) / 2, rel=1e-4)
    assert float(both.total) > 400  # 784 pixels at about log(2) each
    assert mse_per_image(tf.zeros([1, 784]), tf.zeros([1, 784])).numpy()[0] == pytest.approx(784 / 4)


def test_kl_is_zero_only_for_the_standard_normal():
    assert kl_per_dimension(tf.constant(0.0), tf.constant(0.0)).numpy() == 0
    for mu, log_var in ((1.0, 0.0), (0.0, 1.0), (0.0, -1.0), (-2.0, 3.0)):
        assert kl_per_dimension(tf.constant(mu), tf.constant(log_var)).numpy() > 0


def test_kl_agrees_with_numerical_integration():
    mu, sigma = 0.8, 0.5
    z = np.linspace(-10, 10, 200_001)
    log_q = -0.5 * ((z - mu) / sigma) ** 2 - math.log(sigma * math.sqrt(2 * math.pi))
    log_p = -0.5 * z**2 - math.log(math.sqrt(2 * math.pi))
    area = np.trapezoid(np.exp(log_q) * (log_q - log_p), z)
    assert kl_per_dimension(tf.constant(mu), tf.constant(2 * math.log(sigma))).numpy() == pytest.approx(area, rel=1e-4)


def test_a_runaway_variance_is_pulled_back():
    """With log_var clipped to 10 this gradient was zero, and nothing ever brought it back."""
    log_var = tf.Variable(12.0)
    with tf.GradientTape() as tape:
        kl = kl_per_dimension(tf.constant(0.0), log_var)
    assert tape.gradient(kl, log_var).numpy() == pytest.approx(0.5 * (math.exp(12) - 1), rel=1e-4)


def test_elbo_is_reconstruction_plus_beta_kl():
    out = VAE(2)(IMAGES)
    for beta in (0.0, 1.0, 4.0):
        loss = total_loss(IMAGES, out, beta=beta)
        assert float(loss.total) == pytest.approx(float(loss.reconstruction) + beta * float(loss.kl), rel=1e-5)
        assert float(loss.kl) > 0


# Measures


def test_psnr():
    x = tf.zeros([2, 784])
    y = tf.stack([tf.fill([784], 0.1), tf.zeros([784])])
    assert psnr(x, y).numpy() == pytest.approx([20.0, 100.0], rel=1e-4)  # infinite becomes 100


def test_psnr_is_a_mean_over_images():
    """One bad image must not decide the number for all. Pooling the errors would give 13.0."""
    x = tf.zeros([2, 784])
    y = tf.stack([tf.fill([784], 0.01), tf.fill([784], 10 ** (-0.5))])
    assert quality(x, y).psnr == pytest.approx((40 + 10) / 2, rel=1e-3)


def test_ssim():
    assert ssim(IMAGES, IMAGES).numpy() == pytest.approx(np.ones(6), abs=1e-4)
    assert (ssim(IMAGES, 1 - IMAGES).numpy() < 0).all()
    damaged = IMAGES.numpy().reshape(6, 28, 28).copy()
    damaged[:, :8, :8] = 0
    where = ssim_map(IMAGES, tf.constant(damaged.reshape(6, 784))).numpy().mean(axis=0)
    assert where[2, 2] < 0.2 and where[20, 20] == pytest.approx(1, abs=1e-3)


def test_knn():
    rng = np.random.default_rng(0)
    centres = rng.normal(size=(10, 4)) * 20
    labels = np.arange(400) % 10
    codes = centres[labels] + rng.normal(size=(400, 4))
    assert knn_accuracy(codes[:300], labels[:300], codes[300:], labels[300:], chunk=33) == 1.0
    shuffled = rng.permutation(labels[:300])
    assert knn_accuracy(codes[:300], shuffled, codes[300:], labels[300:]) < 0.4


def test_frechet_distance():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(500, 5)) @ rng.normal(size=(5, 5))
    b = rng.normal(size=(500, 5)) @ rng.normal(size=(5, 5)) + 1
    assert frechet_distance(a, a) == pytest.approx(0, abs=1e-6)
    ca, cb = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    root = np.sqrt(np.linalg.eigvals(ca @ cb).real).sum()  # the trace of the square root of A B
    by_hand = ((a.mean(0) - b.mean(0)) ** 2).sum() + np.trace(ca + cb) - 2 * root
    assert frechet_distance(a, b) == pytest.approx(by_hand, rel=1e-6)


# The map and new codes


def test_two_numbers_are_shown_as_they_are():
    codes = np.random.default_rng(0).normal(size=(300, 2)).astype(np.float32)
    plane, at = fit_plane(codes)
    np.testing.assert_allclose(at, codes)
    assert plane.explained == 1.0 and plane.extent[1] - plane.extent[0] == pytest.approx(plane.extent[3] - plane.extent[2])


def test_the_map_of_longer_codes_uses_the_widest_directions():
    rng = np.random.default_rng(0)
    codes = rng.normal(size=(5000, 5)) * [0.1, 5, 0.1, 3, 0.1] + 7
    plane, at = fit_plane(codes)
    assert abs(plane.right[1]) > 0.99 and abs(plane.up[3]) > 0.99 and plane.explained > 0.99
    back = np.array(plane.origin) + at[:, :1] * plane.right + at[:, 1:] * plane.up
    assert np.abs(back - codes).mean() < 0.15


def test_codes_that_are_all_the_same_do_not_break_the_map():
    plane, _ = fit_plane(np.ones((50, 4)))
    assert plane.extent[0] < plane.extent[1] and plane.explained == 1.0


def test_new_codes_look_like_the_old_ones():
    rng = np.random.default_rng(0)
    codes = rng.normal(size=(4000, 3)) @ rng.normal(size=(3, 3)) + [5, 0, -5]
    drawn = draw_codes(code_source(Autoencoder(3), codes), 50_000, seed=1).numpy()
    np.testing.assert_allclose(drawn.mean(axis=0), codes.mean(axis=0), atol=0.06)
    np.testing.assert_allclose(np.cov(drawn.T), np.cov(codes.T), atol=0.15)
    source = code_source(VAE(3), codes)
    assert not source.fitted and source.mean == [0, 0, 0]
    assert kl_by_dimension(Autoencoder(3), IMAGES) is None


# Training


def patterns(n, seed):
    return tf.constant(make_split(n, seed).images.reshape(n, -1).astype(np.float32) / 255)


def batches(x, size=32):
    return tf.data.Dataset.from_tensor_slices(x).batch(size)


def test_first_adam_step_is_the_learning_rate():
    p = tf.Variable([0.0, 0.0])
    Adam([p], lr=0.01).apply([tf.constant([0.001, 500.0])])
    assert p.numpy() == pytest.approx([-0.01, -0.01], rel=1e-3)


@pytest.mark.parametrize("model", [Autoencoder(4, [32]), VAE(2, [32])])
def test_training_lowers_the_loss_and_keeps_the_best_weights(model):
    x, val = patterns(400, 1), patterns(100, 2)
    trainer = Trainer(model, learning_rate=0.005)
    before = trainer.evaluate(val).total
    history = trainer.fit(batches(x), x, val, epochs=8)
    best = min(e.val.total for e in history.epochs)
    assert best < 0.9 * before
    assert trainer.evaluate(val).total == pytest.approx(best, rel=1e-5)
    assert history.epochs[history.best_epoch - 1].val.total == best


def test_validation_uses_the_same_chance_every_time():
    trainer = Trainer(VAE(2, [16]))
    assert trainer.evaluate(IMAGES) == trainer.evaluate(IMAGES)


def test_clipping_keeps_the_direction():
    free, short = VAE(2, [8]), VAE(2, [8])
    for a, b in zip(free.parameters, short.parameters, strict=True):
        b.assign(a)
    seen = []
    for model, limit in ((free, 1e9), (short, 1.0)):
        trainer = Trainer(model, clip_norm=limit)
        trainer.optimizer.apply = seen.append
        tf.random.set_seed(1)
        _, norm = trainer._train_step(IMAGES)
        assert float(norm) > 1
    whole, clipped = (np.concatenate([g.numpy().ravel() for g in gs]) for gs in seen)
    assert np.linalg.norm(clipped) == pytest.approx(1, rel=1e-4)
    assert whole @ clipped == pytest.approx(np.linalg.norm(whole), rel=1e-4)


def test_early_stopping_and_cancelling():
    x = patterns(64, 1)
    # Validation images that are the opposite of the training images get worse while it learns.
    history = Trainer(Autoencoder(2, [16]), 0.01, patience=2).fit(batches(x), x, 1 - x, epochs=50)
    assert history.early_stopped and len(history.epochs) == history.best_epoch + 2
    calls = iter([False, False, False, True])
    history = Trainer(Autoencoder(2, [16])).fit(batches(x), x, x, 50, should_stop=lambda: next(calls))
    assert history.cancelled and len(history.epochs) == 1


def test_a_diverged_run_is_an_error_and_not_a_result():
    x = patterns(64, 1)
    with pytest.raises(TrainingDiverged, match="learning rate"):
        Trainer(VAE(2, [16]), learning_rate=10.0, clip_norm=1e9).fit(batches(x), x, x, epochs=30)
