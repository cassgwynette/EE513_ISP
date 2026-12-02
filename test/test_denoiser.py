"""Regression tests for the synthetic-noise dataset and residual denoiser."""

import numpy as np
import pytest

from notebook_core import load_denoiser_defs, load_learned_denoise_defs

torch = pytest.importorskip("torch")


@pytest.fixture(scope="module")
def defs():
  return load_denoiser_defs()


def test_sample_poisson_gaussian_shape_dtype_range(defs):
  rng = np.random.default_rng(0)
  clean = rng.random((32, 32, 3)).astype(np.float32)

  noisy = defs["sample_poisson_gaussian"](clean, 7.25e-5, 0.0083, rng)

  assert noisy.shape == clean.shape
  assert noisy.dtype == np.float32
  assert noisy.min() >= 0.0
  assert noisy.max() <= 1.0


def test_normalise_sigma_is_monotonic_and_clamped(defs):
  norm = defs["normalise_sigma"]
  values = [norm(0.0), norm(0.01), norm(0.05), norm(0.1), norm(1.0)]

  assert values[0] == 0.0
  assert all(a <= b for a, b in zip(values, values[1:]))
  assert values[-1] == 1.0


def test_dataset_returns_per_patch_sigma(defs):
  """Each sample must carry the sigma of the noise config actually sampled."""
  rng = np.random.default_rng(0)
  clean = [rng.random((64, 64, 3)).astype(np.float32)]
  configs = [(7.25e-5, 0.0083), (2.9e-4, 0.0332)]
  ds = defs["SyntheticPGDataset"](
      clean, configs, patch_size=32, samples_per_epoch=40, seed=1
  )

  sigmas = set()
  for i in range(len(ds)):
    noisy, target, sigma = ds[i]
    assert noisy.shape == (3, 32, 32)
    assert target.shape == (3, 32, 32)
    assert sigma.shape == torch.Size([])
    assert 0.0 <= float(sigma) <= 1.0
    sigmas.add(round(float(sigma), 4))

  assert len(sigmas) > 1, (
      f"all samples returned the same sigma {sigmas}; "
      "per-patch conditioning is broken"
  )


def test_residual_denoiser_output_stays_in_range(defs):
  model = defs["ResidualDenoiser"](
      channels=3, width=16, depth=3, use_sigma_map=True
  ).eval()

  with torch.inference_mode():
    saturated = torch.ones(2, 3, 32, 32)
    for level in [None, 0.0, 1.0, torch.tensor([0.1, 0.9])]:
      out = model(saturated, noise_level=level)
      assert out.min() >= 0.0
      assert out.max() <= 1.0

    random_input = torch.rand(4, 3, 32, 32)
    out = model(
        random_input, noise_level=torch.rand(4)
    )
    assert out.min() >= 0.0
    assert out.max() <= 1.0


def test_learned_tiled_inference_shape_and_range():
  defs = load_learned_denoise_defs()
  model = defs["ResidualDenoiser"](
      channels=3, width=8, depth=3, use_sigma_map=True
  ).eval()
  rng = np.random.default_rng(3)
  rgb = rng.random((48, 40, 3)).astype(np.float32)

  out = defs["denoise_learned_rgb"](
      rgb, model, noise_level=0.1, tile_size=32, overlap=8
  )

  assert out.shape == rgb.shape
  assert out.dtype == np.float32
  assert out.min() >= 0.0
  assert out.max() <= 1.0


def test_learned_inference_requires_noise_level():
  defs = load_learned_denoise_defs()
  model = defs["ResidualDenoiser"](
      channels=3, width=8, depth=3, use_sigma_map=True
  ).eval()
  rgb = np.zeros((16, 16, 3), dtype=np.float32)

  with pytest.raises(ValueError, match="noise_level is required"):
    defs["denoise_learned_rgb"](rgb, model, noise_level=None, tile_size=16)
