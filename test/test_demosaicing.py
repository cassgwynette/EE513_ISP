"""Regression tests for the from-scratch demosaicing implementations."""

import numpy as np
import pytest

from notebook_core import load_demosaic_scoring_defs, load_isp_defs

PATTERN = np.array([[0, 1], [3, 2]], dtype=np.intp)  # RGGB
VALUE = 0.5


@pytest.fixture(scope="module")
def isp():
  return load_isp_defs()


@pytest.fixture(scope="module")
def scoring():
  return load_demosaic_scoring_defs()


def _constant_bayer(size: int = 64) -> np.ndarray:
  return np.full((size, size), VALUE, dtype=np.float32)


def test_bilinear_reproduces_constant_image(isp):
  """Bilinear interpolation must recover a constant mosaic exactly."""
  rgb = isp["demosaic_bilinear"](_constant_bayer(), PATTERN)

  assert rgb.shape == (64, 64, 3)
  assert rgb.dtype == np.float32
  interior = rgb[4:-4, 4:-4, :]
  assert np.allclose(interior, VALUE, atol=1e-6), (
      f"bilinear constant-mosaic deviation: {np.abs(interior - VALUE).max():.2e}"
  )


def test_mhc_reproduces_constant_image(isp):
  """The MHC gradient-correction terms must vanish on a constant signal."""
  rgb = isp["demosaic_mhc"](_constant_bayer(), PATTERN)

  assert rgb.shape == (64, 64, 3)
  assert rgb.dtype == np.float32
  interior = rgb[4:-4, 4:-4, :]
  assert np.allclose(interior, VALUE, atol=1e-6), (
      f"MHC constant-mosaic deviation: {np.abs(interior - VALUE).max():.2e}"
  )


def test_mhc_matches_published_five_by_five_kernels(isp, scoring):
  """The compact MHC must agree with the published 5x5 filter reference."""
  rng = np.random.default_rng(1234)
  smooth = rng.normal(0.5, 0.15, (96, 96)).astype(np.float32)
  # Blur so gradients are realistic rather than pixel-to-pixel noise.
  for _ in range(3):
    smooth = (
        np.pad(smooth, 1, mode="reflect")[0:-2, 1:-1]
        + np.pad(smooth, 1, mode="reflect")[2:, 1:-1]
        + np.pad(smooth, 1, mode="reflect")[1:-1, 0:-2]
        + np.pad(smooth, 1, mode="reflect")[1:-1, 2:]
    ) / 4.0
  bayer = np.clip(smooth, 0.0, 1.0).astype(np.float32)

  compact = isp["demosaic_mhc"](bayer, PATTERN)
  reference = scoring["demosaic_mhc_reference"](bayer)
  max_diff = float(np.abs(compact - reference).max())
  assert max_diff < 1e-5, (
      f"compact MHC differs from published 5x5 kernels by {max_diff:.2e}"
  )


def test_demosaic_preserves_sampled_values(isp):
  """Measured Bayer samples must survive demosaicing on their own colour plane."""
  rng = np.random.default_rng(7)
  bayer = rng.uniform(0.0, 1.0, (32, 32)).astype(np.float32)
  rgb = isp["demosaic_mhc"](bayer, PATTERN)

  assert np.array_equal(rgb[0::2, 0::2, 0], bayer[0::2, 0::2])  # R at R
  assert np.array_equal(rgb[1::2, 1::2, 2], bayer[1::2, 1::2])  # B at B
  green_sites = np.zeros(bayer.shape, dtype=bool)
  green_sites[0::2, 1::2] = True
  green_sites[1::2, 0::2] = True
  assert np.array_equal(rgb[..., 1][green_sites], bayer[green_sites])
