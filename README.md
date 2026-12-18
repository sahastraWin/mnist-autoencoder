<div align="center">

# mnist-autoencoder

**What does a neural network keep when it may only remember two numbers?**

Plain, denoising and variational autoencoders built from scratch on TensorFlow,<br>
with a web app that lets you walk through what they learned.

[![CI](https://github.com/sahastraWin/mnist-autoencoder/actions/workflows/ci.yml/badge.svg)](https://github.com/sahastraWin/mnist-autoencoder/actions/workflows/ci.yml)
![Python 3.11 | 3.12](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB?logo=python&logoColor=white)
![TensorFlow 2.18+](https://img.shields.io/badge/TensorFlow-2.18%2B-FF6F00?logo=tensorflow&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Next.js 16](https://img.shields.io/badge/Next.js-16-000000?logo=nextdotjs&logoColor=white)
[![MIT](https://img.shields.io/badge/License-MIT-b04a08)](LICENSE)

[Quick start](#quick-start) · [Results](#results) · [The models](#the-three-models) · [Decisions](#decisions) · [Architecture](#architecture)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/app-map-dark.jpg">
  <img src="docs/app-map.jpg" alt="The map of the latent space: a sheet of decoded digits with a loupe over a 6" width="900">
</picture>

</div>

## In short

- **No Keras layers and no `model.fit()`.** The layers, losses, KL term, reparameterization trick, Adam
  and the training loop are written on `tf.Module` and `tf.GradientTape`.
- **Measured, not claimed.** Five configurations, three seeds each on digits, a sweep over beta, and a
  separate classifier that judges generated images.
- **The decoder runs in the browser.** The picture under the loupe follows the pointer without a request.
- **Works right after cloning.** Ten trained models are included. No API key and no GPU are needed.
- **Tested.** 85 Python tests with 99% coverage, plus lint, types and a production build in CI.

## A look inside

| Repair a damaged picture | Blend one picture into another |
|---|---|
| [![Repair](docs/app-repair.jpg)](docs/app-repair.jpg) | [![Blend](docs/app-blend.jpg)](docs/app-blend.jpg) |
| Add noise or a hole, or draw your own digit, and compare what five models make of it. | Walk in a straight line between two codes, while a classifier reads every frame. |

| Page | What you can do |
|---|---|
| **Map** | Move a loupe over the latent space and see any code decoded live |
| **Repair** | Damage a picture and compare the reconstructions |
| **Blend** | Interpolate between two pictures, with a pixel cross-fade for comparison |
| **Invent** | Decode random codes and see how many are recognised |
| **Compare** | All measurements, the noise curves and the beta trade-off |
| **Train** | Train your own model and watch the loss while it learns |

## Quick start

**With Docker**

```bash
git clone https://github.com/sahastraWin/mnist-autoencoder.git
cd mnist-autoencoder
docker compose up --build         # then open http://localhost:3050
```

**Without Docker**, with Python 3.11 or 3.12 and Node 24:

```bash
python -m venv .venv
source .venv/bin/activate         # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py serve              # API on http://localhost:8050
```

In a second terminal:

```bash
npm --prefix web ci
npm --prefix web run dev          # app on http://localhost:3050
```

The datasets (12 and 30 MB) are downloaded and checked the first time you train. Every setting is
optional and described in [.env.example](.env.example).

## Results

Digits, 10,000 test images, mean ± standard deviation of three seeds:

| Model | Code | PSNR (dB) | SSIM | KL (nats) | 5-NN on codes | New images recognised | Distance to real images |
|---|---|---|---|---|---|---|---|
| Plain | 32 | **23.70 ± 0.01** | **0.951** | - | 95.5% | 35.3% | 22.7 ± 0.9 |
| Denoising | 32 | 21.71 ± 0.04 | 0.925 | - | 95.5% | 34.8% | 24.4 ± 0.7 |
| Variational | 32 | 21.23 ± 0.06 | 0.914 | 23.9 | **96.0%** | 52.6% | **12.2 ± 0.7** |
| Plain | 2 | 15.20 ± 0.02 | 0.697 | - | 80.4% | 74.2 ± 6.1% | 40.3 ± 8.2 |
| Variational | 2 | 15.21 ± 0.06 | 0.694 | 6.9 | 80.0% | 75.8 ± 2.2% | 25.5 ± 2.4 |

- **5-NN on codes**: how often the five nearest training codes name the right class. The models never
  see a label.
- **Recognised**: the share of 5,000 generated images that a separate classifier (98.3% right on real
  digits) assigns to one class with at least 90% certainty. Real test images get 94.8%.
- **Distance**: Fréchet distance in the features of that classifier. Real images among themselves get
  0.5. It is the idea of FID with a small network, so it cannot be compared with published FID values.

What I take from it:

1. **The length of the code matters more for sharp copies than the KL term.** Going from 32 to 2
   numbers costs 8.5 dB. Adding the KL term costs 2.5 dB at 32 numbers, and nothing measurable at 2.
   Comparing a plain model with 32 numbers to a VAE with 2, as is often done, mixes up the two.
2. **"A plain autoencoder cannot generate" is too simple.** If a normal distribution is fitted to its
   codes afterwards, its samples are recognised as often as those of the VAE at 2 numbers. What the KL
   term improves at both lengths is how close the samples are to real images as a whole.
3. **No sampler here is close to real images.** The best distance is 12, against 0.5. These are small
   dense networks.
4. **Recognised and distance disagree, so both are needed.** Two numbers give blurry, typical digits
   that are easy to read. 32 numbers give more variety and more nonsense.

### Denoising

PSNR against the clean image, for Gaussian noise:

| Noise σ | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 |
|---|---|---|---|---|---|
| Damaged image | **22.67** | 16.74 | 13.33 | 11.00 | 9.38 |
| After the plain model | 17.64 | 14.34 | 12.51 | 11.31 | 10.52 |
| After the denoising model | 22.51 | **21.99** | **20.50** | **18.67** | **16.98** |

At σ = 0.3 the denoising model is 8.0 dB better than the plain one, although it was trained only at
0.2. At σ = 0.1 it is better to leave the image alone.

### Beta

The VAE with 32 numbers on digits. One seed, except for β = 1:

| β | PSNR | KL | Active numbers | Recognised | Distance |
|---|---|---|---|---|---|
| 0.1 | 23.94 | 74.4 | 32 | 25.5% | 49.8 |
| 0.5 | 22.47 | 35.2 | 28 | 45.8% | 15.0 |
| 1 | 21.23 | 23.9 | 21 | 52.6% | 12.2 |
| 2 | 19.80 | 14.9 | 14 | 62.4% | 10.9 |
| 4 | 17.93 | 9.0 | 8 | 68.0% | 13.1 |
| 10 | 14.29 | 2.8 | 2 | 60.8% | 57.2 |

A higher β buys samples with sharpness, up to about 2. After that the model switches off so many
numbers that the samples move away from real images again.

### Clothes

One seed on Fashion-MNIST: plain 21.78, denoising 20.00 and variational 19.85 dB with 32 numbers,
16.85 and 16.76 dB with 2. Clothes need a longer code than 2: 5-NN falls from 84% to 72%. The
judge is only 87% right here and is certain about only 64% of real images, so its numbers say less.

A training takes two to three and a half minutes on a CPU with 24 threads.
`python main.py benchmark` repeats everything in about 75 minutes and writes
[benchmarks/results.json](benchmarks/results.json).

## The three models

```
Plain        x ─► 256 ─► 128 ─► z ─► 128 ─► 256 ─► x'          loss(x, x')

Denoising    x ─► noise ─► 256 ─► 128 ─► z ─► 128 ─► 256 ─► x'   loss(x, x'), x is the clean image

Variational  x ─► 256 ─► 128 ─┬► μ ───────┐
                              └► log σ² ──┴► z = μ + σ·ε ─► 128 ─► 256 ─► x'
                                             ε ~ N(0, 1)         loss(x, x') + β·KL
```

**Plain.** Copies its input. Because the code is much shorter than 784 pixels, it has to find out
what digits have in common.

**Denoising.** Sees a damaged image and is scored against the clean one, so copying pixels is no
longer a good answer.

**Variational.** The encoder answers with a normal distribution for each image, and the KL term keeps
these close to N(0, 1). The loss is the negative ELBO:

```
log p(x) ≥ E_q[log p(x|z)] - KL(q(z|x) || p(z))
```

### The reparameterization trick

"Draw z from N(μ, σ²)" has no derivative, so the encoder could not learn. The chance is moved into a
variable that depends on no parameter:

```
before:  μ, σ ─► [ draw z ] ─► loss        the gradient stops at the draw
after:   μ, σ ─► z = μ + σ·ε ─► loss       dz/dμ = 1,  dz/dσ = ε
                      ▲
                 ε ~ N(0, 1)
```

z has the same distribution as before: its mean is μ, its variance is σ²·1, and a normal distribution
that is moved and stretched stays normal.

### The KL term

```
KL(N(μ, σ²) || N(0, 1)) = E_q[log q(z) - log p(z)]
                        = E_q[-log σ - (z-μ)²/2σ² + z²/2]
                        = -log σ - 1/2 + (σ² + μ²)/2
                        = -½ (1 + log σ² - μ² - σ²)
```

It is zero only for μ = 0 and σ = 1. A test compares it with numerical integration.

## Decisions

| Decision | Reason |
|---|---|
| No activation on the code | ReLU would cut off the negative half, and a sigmoid would press the codes into a box |
| Sigmoid on the output, loss from the logits | Pixels are between 0 and 1. Computing the loss from logits avoids log(0) without clipping, and clipping gives the most wrong pixels a gradient of zero |
| Sum over pixels, mean over images | With a mean over pixels the KL term would weigh 784 times more |
| The encoder gives log σ² and not σ | Any number is allowed, and σ is always positive. It is not clipped, so that the KL term can pull a runaway value back |
| BCE and not MSE by default | Its gradient does not vanish when a pixel is confidently wrong. MSE is an option |
| Gradient clipping at 1000, not at the usual 1 | With a loss summed over 784 pixels, the gradient has a length of about 90. A limit of 1 shortens every step, and it gave slightly worse results in a short trial. The limit is only there for accidents |
| Validation always uses the same noise | Otherwise a lucky draw could decide which epoch is kept |
| PSNR for each image, then the mean | One PSNR for the whole set is ruled by the worst images. A perfect copy counts as 100 dB |
| The decoder runs in the browser | The picture under the loupe follows the pointer without a request. It needs about 234,000 multiplications |

A run ends with an error if the loss is no longer a number. It ends with a warning if the KL term has
switched off every number of the code, or if the model is hardly better than the average image.

## Plots

| | |
|---|---|
| ![Reconstructions](docs/1-reconstructions.png) | ![Codes](docs/2-codes.png) |
| ![Atlas](docs/3-atlas.png) | ![Interpolation](docs/4-interpolation.png) |
| ![Loss terms](docs/5-loss-terms.png) | ![Denoising](docs/6-denoising.png) |
| ![Generation](docs/7-generation.png) | ![Similarity](docs/8-similarity.png) |

The fourth plot shows why straight lines between codes are risky: halfway between a 3 and an 8, the
plain model passes through shapes that are no digit. The VAE with two numbers always shows something
like a digit, but it does not even reproduce the two ends.

## Usage

```bash
python main.py train --config experiments/configs/vae.yaml
python main.py train --config experiments/configs/vae_32d.yaml --beta 4 --dataset fashion_mnist
python main.py compare
python main.py reconstruct --model-type dae --image digit.png
python main.py generate --n-samples 64
python main.py interpolate --digit1 3 --digit2 8
python main.py plots --folder docs
python main.py benchmark
```

`--model-type` takes the newest model of that kind. `--run` with an id from `compare` takes a
certain one. Every training is saved under its own id, so nothing is overwritten.

## Architecture

```mermaid
flowchart TB
    subgraph browser [Browser]
        UI[Next.js app]
        DEC[Decoder in TypeScript]
    end
    subgraph server [Python]
        API[FastAPI]
        JOB[Training job]
        CLI[Command line]
        CORE[Models, losses, Adam, trainer]
    end
    RUNS[(Runs: weights and measurements)]
    UI -- /api --> API
    UI --> DEC
    API -- decoder weights --> DEC
    API --> JOB --> CORE
    API --> CORE
    CLI --> CORE
    CORE <--> RUNS
```

| Folder | What is in it |
|---|---|
| [`src/models/`](src/models) | Layers, the three models, losses, Adam, trainer, metrics, judge, latent space, plots |
| [`src/api/`](src/api) | The web API |
| [`experiments/`](experiments) | Configs, the runner, saved runs and the trained models that come with the project |
| [`benchmarks/`](benchmarks) | Everything behind the tables above |
| [`web/`](web) | The Next.js app |
| [`tests/`](tests) | Python tests on made-up patterns, so that nothing is downloaded |

## Tests

```bash
pip install -r requirements-dev.txt
pytest                   # 85 tests, 99% coverage
npm --prefix web test
```

CI also runs ruff, mypy, ESLint, the TypeScript compiler and a production build, on Python 3.11 and 3.12.

## Limits and next steps

- Dense networks only. Convolutions would give sharper images with fewer parameters.
- The API has no login and listens on localhost only.
- The classifier that judges new images is trained on the same training set as the models.
- Next: a learned prior or a small flow over the codes, which should help most where the samples are
  weakest.

## License

MIT
