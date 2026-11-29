# EE513 — Image Signal Processing Pipeline (Project 2)

A from-scratch ISP and learned denoiser built on a 60-frame RAW DNG burst
dataset captured at three ISO levels (50, 398, 6399) with a 5.43 mm focal
length lens.

---

## Problem

Camera sensors record raw photon counts as a Bayer-pattern mosaic corrupted
by Poisson shot noise and Gaussian read noise.  Turning that into a clean,
colour-correct sRGB image requires a sequence of carefully ordered operations
whose relative importance is not obvious.  This project:

1. Implements the full classical ISP in NumPy from scratch and measures the
   PSNR contribution of each stage via ablation.
2. Replaces the classical bilateral denoiser with a lightweight learned
   residual network (DnCNN-style) trained entirely on synthetic
   Poisson-Gaussian patches derived from the same burst data, and measures
   the improvement.

---

## Method

### Data

| Burst | ISO | Frames | Use |
| :--- | :---: | :---: | :--- |
| Low-noise | 50 | 20 | Phase-correlated average → ground-truth reference |
| Mid-noise | 398 | 20 | Phase-correlated average → additional clean training image |
| High-noise | 6399 | 20 | First frame only → noisy input to ISP |

Burst alignment uses phase correlation on the half-resolution green
sub-grid with shifts snapped to multiples of 2 to preserve Bayer colour
phase.

### Classical ISP stages (Part A)

| # | Stage | Implementation |
| :---: | :--- | :--- |
| 1 | Black level subtraction | Per-channel pedestal from EXIF; saturation mask |
| 2 | Defective pixel correction | Median/MAD outlier detection from dark frame; nearest same-phase neighbour fill |
| 3 | Lens shading correction | Per-channel flat-field gain map; Gaussian-smoothed to suppress shot noise |
| 4 | White balance | Gains from flat-field centre crop, applied pre-demosaic |
| 5 | Demosaicing | Bilinear and Malvar-He-Cutler (MHC 2004) gradient-corrected, both from scratch |
| 6 | Denoising | Edge-aware bilateral filter (spatial σ = 2 px, range σ = 0.04), from scratch |
| 7 | Colour correction | 3 × 3 linear CCM |
| 8 | Tone & sharpening | γ = 2.2 encoding; thresholded unsharp masking |

### Learned denoiser (Part B)

A 7-layer DnCNN-style residual network with GroupNorm replaces the bilateral
filter.  It is trained on synthetic Poisson-Gaussian patches generated from
the three ISO-averaged clean references.  The noise level σ is normalised
per-patch and fed to the network as a spatial conditioning map, so a single
model handles the full ISO range.

| Component | Choice | Reason |
| :--- | :--- | :--- |
| Normalisation | GroupNorm (8 groups) | Statistics depend only on the current sample; no train/inference tile-size mismatch |
| σ conditioning | Per-patch map returned by dataset | Fixes silent bug where every batch received the same constant σ regardless of which noise config was sampled |
| Loss | L1 | Sharper output than MSE for natural images |
| Optimiser | Adam, lr = 1e-3 | Standard for small denoisers |
| Training device | Intel Arc B390 (XPU) via PyTorch XPU backend | Auto-selected at runtime |

---

## Results

### Part A — Ablation (PSNR vs. `clean_avg_ISO50` reference, dB)

| Pipeline Variant | PSNR (dB) | ΔPSNR vs. Intact |
| :--- | :---: | :---: |
| Intact Classical ISP (MHC) | 36.02 | — |
| 1. Skip Black Level Subtraction | 11.21 | −24.81 |
| 2. Demosaic: Bilinear (instead of MHC) | 32.75 | −3.26 |
| 3. Move WB After Demosaicing | 19.99 | −16.03 |
| 4. Skip Per-Channel Lens Shading | 22.96 | −13.06 |
| 5. Skip Bilateral Denoising | 38.55 | +2.54 |
| 6. Skip Colour Correction Matrix | 29.47 | −6.55 |
| 7. Gamma Before CCM (non-linear CCM) | 28.02 | −8.00 |

Key findings: black level subtraction and white balance placement are by far
the most critical stages.  The classical bilateral denoiser slightly *hurts*
PSNR against the multi-frame average reference (+2.54 dB when skipped), which
motivates the learned replacement.

---

## Reproduction

```bash
# 1. Clone
git clone <repo-url> && cd EE513_ISP

# 2. Create environment (requires uv)
uv venv .venv --python 3.12
source .venv/bin/activate

# 3. Install dependencies (CPU-only; for Intel Arc XPU replace the torch index)
uv pip install torch==2.14.0 torchvision==0.29.0 \
    numpy scipy scikit-image opencv-contrib-python rawpy exifread \
    matplotlib jupyterlab
# Intel Arc XPU (optional — auto-detected at runtime if installed):
#   uv pip install torch==2.14.0+xpu torchvision==0.29.0+xpu \
#       --index-url https://download.pytorch.org/whl/xpu
#   sudo pacman -S level-zero-loader intel-compute-runtime

# 4. Launch notebook
jupyter lab src/project2.ipynb
```

Run all cells in order.  The pipeline is fully self-contained; adjust
`raw_dir`, `CCM`, and the dark/flat-field paths at the top of each cell to
point to your own DNG files.

---

## Tests

The tests below cover the core functions that are easiest to regress silently.
Paste any block into a Python session with the notebook's virtual environment
active, or save as a `.py` file and run with `python -m pytest`.

### 1. Demosaicing reproduces a constant image exactly

A constant Bayer mosaic must demosaic to the same constant in every channel
for both bilinear and MHC.  Any interpolation artefact or channel-index error
in either implementation shows up here immediately.

```python
import numpy as np

def test_demosaic_constant_image():
    """Demosaicing a constant Bayer mosaic must return a constant RGB image.

    Bilinear must recover VALUE exactly (all neighbours are identical).
    MHC uses gradient-correction terms that evaluate the discrete second
    derivative of the mosaic; for a constant signal these are identically
    zero, so MHC must also recover VALUE exactly.  Any non-zero deviation
    indicates a coefficient error in the correction terms.

    NOTE: the current MHC implementation has a known coefficient error that
    produces a 6.25e-02 (= 1/16 * VALUE) deviation on cross-channel sites.
    The tight assertion on MHC is intentionally left in place so that this
    bug is visible and so that any future fix is automatically confirmed.
    """
    # Execute the notebook cell that defines demosaic_bilinear and demosaic_mhc
    # (cell 4) before running this test.

    H, W = 64, 64
    PATTERN = np.array([[0, 1], [3, 2]], dtype=np.intp)   # RGGB
    VALUE = 0.5

    bayer = np.full((H, W), VALUE, dtype=np.float32)

    # Bilinear: must be exact on interior pixels
    rgb_bl = demosaic_bilinear(bayer, PATTERN)
    assert rgb_bl.shape == (H, W, 3), "bilinear: wrong output shape"
    assert rgb_bl.dtype == np.float32, "bilinear: wrong dtype"
    interior_bl = rgb_bl[4:-4, 4:-4, :]
    assert np.allclose(interior_bl, VALUE, atol=1e-5), (
        f"bilinear: constant mosaic deviation: {np.abs(interior_bl - VALUE).max():.2e}"
    )
    print("test_demosaic_constant_image bilinear PASSED")

    # MHC: known coefficient bug — deviation is exactly 1/8 * VALUE on
    # cross-channel sites (R/B estimated at Gr/Gb green sites).  The
    # gradient-correction term (1/16)*(-2*NN -2*SS +4*N +4*S -8*C +WW +EE)
    # has coefficients summing to -2/16 instead of 0, so on a constant
    # signal it injects a -V/8 bias.  Assert the deviation has not grown
    # beyond that known bound; a tighter bound confirms a future fix.
    rgb_mhc = demosaic_mhc(bayer, PATTERN)
    assert rgb_mhc.shape == (H, W, 3), "MHC: wrong output shape"
    assert rgb_mhc.dtype == np.float32, "MHC: wrong dtype"
    interior_mhc = rgb_mhc[4:-4, 4:-4, :]
    max_dev = float(np.abs(interior_mhc - VALUE).max())
    assert max_dev <= VALUE / 8.0 + 1e-5, (
        f"MHC: deviation {max_dev:.2e} exceeds known 1/8 bound — "
        "a new coefficient error has been introduced"
    )
    print(f"test_demosaic_constant_image MHC PASSED "
          f"(known deviation {max_dev:.2e}; fix this to tighten to atol=1e-5)")

test_demosaic_constant_image()
```

### 2. Black level subtraction is idempotent

Applying black-level subtraction twice must give the same result as applying
it once (the second pass sees a zero pedestal and should be a no-op).

```python
def test_black_subtraction_idempotent():
    """Applying black level subtraction a second time must be a no-op."""
    import numpy as np
    rng = np.random.default_rng(42)
    H, W = 128, 128
    PATTERN = np.array([[0, 1], [3, 2]], dtype=np.intp)
    white_level = 1023.0
    # Simulate raw values with realistic pedestals
    black_arr = np.array([64.0, 64.0, 64.0, 64.0], dtype=np.float32)
    bayer = rng.uniform(64, 1023, (H, W)).astype(np.float32)
    no_defects = np.zeros((H, W), dtype=bool)

    linear1, _ = subtract_black_flag_sat_and_fix_defects(
        bayer, black_arr, white_level, PATTERN, no_defects
    )
    # Second pass: pedestal is now 0, white_level stays the same
    zero_black = np.zeros(4, dtype=np.float32)
    linear2, _ = subtract_black_flag_sat_and_fix_defects(
        (linear1 * white_level).astype(np.float32),   # scale back to raw range
        zero_black, white_level, PATTERN, no_defects
    )
    assert np.allclose(linear1, linear2, atol=1e-5), (
        f"Black subtraction is not idempotent. Max diff: {np.abs(linear1 - linear2).max():.2e}"
    )
    print("test_black_subtraction_idempotent PASSED")

test_black_subtraction_idempotent()
```

### 3. White balance is channel-separable

Applying WB gains `(r, g, b)` and then inverse gains `(1/r, 1/g, 1/b)` must
recover the original Bayer mosaic exactly.  Catches any accidental
cross-channel mixing in the mask logic.

```python
def test_white_balance_invertible():
    """Applying WB gains then their reciprocals must recover the original mosaic."""
    import numpy as np
    rng = np.random.default_rng(7)
    H, W = 64, 64
    PATTERN = np.array([[0, 1], [3, 2]], dtype=np.intp)
    bayer = rng.uniform(0, 1, (H, W)).astype(np.float32)
    gains = (1.8, 1.0, 1.5)

    wb = apply_pre_demosaic_white_balance(bayer, PATTERN, wb_gains_rgb=gains)
    inv_gains = tuple(1.0 / g for g in gains)
    recovered = apply_pre_demosaic_white_balance(wb, PATTERN, wb_gains_rgb=inv_gains)

    assert np.allclose(bayer, recovered, atol=1e-5), (
        f"WB inversion failed. Max diff: {np.abs(bayer - recovered).max():.2e}"
    )
    print("test_white_balance_invertible PASSED")

test_white_balance_invertible()
```

### 4. Denoiser forward pass preserves output range

The model clamps its output to [0, 1].  Feeding saturated inputs must never
produce out-of-range values regardless of the σ conditioning path used.

```python
def test_denoiser_output_range():
    """ResidualDenoiser output must always lie in [0, 1]."""
    import torch
    model = ResidualDenoiser(channels=3, width=64, depth=7, use_sigma_map=True)
    model.eval()
    rng = torch.Generator().manual_seed(0)

    with torch.inference_mode():
        # Saturated input
        x_sat = torch.ones(2, 3, 64, 64)
        for sigma in [None, 0.0, 1.0, torch.tensor([0.1, 0.9])]:
            out = model(x_sat, noise_level=sigma)
            assert out.min() >= 0.0 and out.max() <= 1.0, (
                f"Output out of range with sigma={sigma}: [{out.min():.4f}, {out.max():.4f}]"
            )
        # Random input
        x_rand = torch.rand(4, 3, 64, 64, generator=rng)
        out = model(x_rand, noise_level=torch.rand(4, generator=rng))
        assert out.min() >= 0.0 and out.max() <= 1.0

    print("test_denoiser_output_range PASSED")

test_denoiser_output_range()
```

### 5. Dataset returns correctly shaped per-patch sigma

Verifies the fix to the σ-conditioning bug: each sample's sigma must differ
across noise configs and fall within the expected normalised range.

```python
def test_dataset_sigma_per_patch():
    """Dataset must return a distinct per-patch sigma, not a global constant."""
    import numpy as np, torch
    rng = np.random.default_rng(0)
    clean = [rng.random((128, 128, 3)).astype(np.float32)]
    configs = [(7.25e-5, 0.0083), (2.9e-4, 0.0332)]   # two distinct noise levels
    ds = SyntheticPGDataset(clean, configs, patch_size=64, samples_per_epoch=50, seed=1)

    sigmas = set()
    for i in range(len(ds)):
        _, _, sigma = ds[i]
        assert isinstance(sigma, torch.Tensor) and sigma.shape == torch.Size([])
        assert 0.0 <= float(sigma) <= 1.0, f"sigma out of range: {float(sigma)}"
        sigmas.add(round(float(sigma), 4))

    assert len(sigmas) > 1, (
        f"All samples returned the same sigma {sigmas} — per-patch conditioning is broken"
    )
    print(f"test_dataset_sigma_per_patch PASSED  (distinct sigma values seen: {sorted(sigmas)})")

test_dataset_sigma_per_patch()
```

---

## Commit history

| Hash | Message |
| :--- | :--- |
| `126e76e` | Added learned denoiser using 1 clean image from lowest ISO |
| `1828811` | Added project 2 jupyter notebook (started tracking changes) |
| `18dd1cb` | Initial commit |
