"""Regression tests for the early classical ISP stages."""

import numpy as np
import pytest

from notebook_core import load_isp_defs

PATTERN = np.array([[0, 1], [3, 2]], dtype=np.intp)  # RGGB


@pytest.fixture(scope="module")
def isp():
  return load_isp_defs()


def test_black_subtraction_is_idempotent(isp):
  """A second black-level pass with a zero pedestal must be a no-op."""
  rng = np.random.default_rng(42)
  black_arr = np.full(4, 64.0, dtype=np.float32)
  white_level = 1023.0
  bayer = rng.uniform(64.0, white_level, (128, 128)).astype(np.float32)
  no_defects = np.zeros(bayer.shape, dtype=bool)

  linear1, _ = isp["subtract_black_flag_sat_and_fix_defects"](
      bayer, black_arr, white_level, PATTERN, no_defects
  )
  linear2, _ = isp["subtract_black_flag_sat_and_fix_defects"](
      (linear1 * white_level).astype(np.float32),
      np.zeros(4, dtype=np.float32),
      white_level,
      PATTERN,
      no_defects,
  )

  assert np.allclose(linear1, linear2, atol=1e-5), (
      f"black subtraction is not idempotent: "
      f"{np.abs(linear1 - linear2).max():.2e}"
  )


def test_defective_pixel_fill_uses_same_bayer_phase(isp):
  """A flagged pixel must be replaced by a value from its own colour phase."""
  bayer = np.full((16, 16), 0.25, dtype=np.float32)
  bayer[4, 4] = 1.0
  black_arr = np.zeros(4, dtype=np.float32)
  defect_mask = np.zeros(bayer.shape, dtype=bool)
  defect_mask[4, 4] = True

  fixed, _ = isp["subtract_black_flag_sat_and_fix_defects"](
      bayer, black_arr, 1.0, PATTERN, defect_mask
  )

  assert fixed[4, 4] == pytest.approx(0.25, abs=1e-6)
  # Defect repair must not disturb the rest of the mosaic.
  untouched = defect_mask.copy()
  untouched[4, 4] = False
  assert np.allclose(
      fixed[untouched], bayer[untouched] / 1.0, atol=1e-6
  )


def test_white_balance_is_invertible(isp):
  """WB gains followed by their reciprocals must recover the original mosaic."""
  rng = np.random.default_rng(7)
  bayer = rng.uniform(0.0, 1.0, (64, 64)).astype(np.float32)
  gains = (1.8, 1.0, 1.5)

  wb = isp["apply_pre_demosaic_white_balance"](
      bayer, PATTERN, wb_gains_rgb=gains
  )
  recovered = isp["apply_pre_demosaic_white_balance"](
      wb, PATTERN, wb_gains_rgb=tuple(1.0 / g for g in gains)
  )

  assert np.allclose(bayer, recovered, atol=1e-5), (
      f"WB inversion failed: {np.abs(bayer - recovered).max():.2e}"
  )


def test_bayer_channel_masks_partition_the_grid(isp):
  """R, G, and B masks must be disjoint and cover every pixel exactly once."""
  _, r_mask, g_mask, b_mask = isp["build_bayer_channel_masks"](
      (32, 32), PATTERN
  )
  coverage = r_mask.astype(np.int8) + g_mask.astype(np.int8) + b_mask.astype(np.int8)

  assert np.all(coverage == 1)
  assert np.array_equal(r_mask | g_mask | b_mask, np.ones((32, 32), dtype=bool))
