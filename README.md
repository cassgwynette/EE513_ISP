# EE513 — Image Signal Processing Pipeline (Project 2)

A from-scratch ISP and learned denoiser built on a 60-frame RAW DNG burst
dataset captured at three ISO levels (50, 398, 6399) with a 5.43 mm focal
length lens.  The pipeline lives in `src/project2.ipynb`, the measurements are
recorded in `results2.json`, and the written report is `report.tex`.

---

## Problem

Camera sensors record raw photon counts as a Bayer-pattern mosaic corrupted
by Poisson shot noise and Gaussian read noise.  Turning that into a clean,
colour-correct sRGB image requires a sequence of carefully ordered operations
whose relative importance is not obvious.  This project:

1. Implements the full classical ISP in NumPy from scratch and measures the
   PSNR contribution of each stage via ablation.
2. Replaces the classical bilateral denoiser with a lightweight learned
   residual network (DnCNN-style), trained on synthetic Poisson-Gaussian
   patches derived from the same burst data, and measures the improvement.
3. Exports the learned denoiser to ONNX, benchmarks it, and uses a pretrained
   Faster R-CNN detector to compare phone-ISP, full-ISP, and minimal-RAW
   outputs.

---

## Method

### Data and burst handling

The dataset contains 60 DNG frames: 20 frames at each of ISO 50, 398, and
6399.  Full-resolution Bayer mosaics are aligned with phase correlation on
the half-resolution green sub-grid; estimated shifts are snapped to even
pixels so the Bayer colour phase is preserved.

Each 20-frame burst is split into a training half (frames 0–9) and a withheld
half (frames 10–19).  The training-half average supplies clean references for
denoiser training; the withheld-half average supplies the evaluation
reference; the first withheld frame is the noisy test input.  Per-ISO noise
parameters are fitted from the training half with a photon-transfer-curve fit
of `var(signal) = gain * signal + read_sigma^2` in normalised `[0, 1]` units.

| Burst | ISO | Frames | Use |
| :--- | :---: | :---: | :--- |
| Low-noise | 50 | 20 (10 + 10) | Training-half average → clean training reference; withheld-half average → evaluation reference |
| Mid-noise | 398 | 20 (10 + 10) | Same split, second clean training reference and matched evaluation |
| High-noise | 6399 | 20 (10 + 10) | Same split, noisy evaluation input from the first withheld frame |

### Classical ISP stages (Part A)

| # | Stage | Implementation |
| :---: | :--- | :--- |
| 1 | Black level, saturation, defects | Per-channel pedestal from EXIF; saturation mask; median/MAD hot-pixel detection from a dark frame with same-phase neighbour fill |
| 2 | Lens shading correction | Per-channel flat-field gain map, Gaussian-smoothed to suppress shot noise |
| 3 | White balance | Gains computed from a flat-field centre crop; applied pre-demosaic |
| 4 | Demosaicing | Bilinear and Malvar-He-Cutler (MHC 2004) gradient-corrected, both from scratch |
| 5 | Denoising | Edge-aware bilateral filter (spatial σ = 2 px, range σ = 0.04) as the classical baseline; replaced by the learned model in Part B |
| 6 | Colour correction | 3 × 3 linear CCM |
| 7 | Tone and sharpening | γ = 2.2 encoding; thresholded unsharp masking |

The demosaic-scoring cell uses the published MHC 5 × 5 kernels as an
independent reference, and the compact `demosaic_mhc()` used by the ISP
pipeline is regression-tested against those kernels.

### Learned denoiser (Part B)

A 7-layer DnCNN-style residual network with GroupNorm replaces the bilateral
filter.  It is trained on synthetic Poisson-Gaussian patches generated from
the three ISO training-half averages.  The noise level is normalised per patch
and supplied to the network as a spatial conditioning map, so one model
covers the full ISO range.

| Component | Choice | Reason |
| :--- | :--- | :--- |
| Architecture | 7-layer residual CNN, 64 base channels, 189,059 parameters | Small enough for full-frame tiled inference |
| Normalisation | GroupNorm (8 groups) | Statistics depend only on the current sample; no train/inference tile-size mismatch |
| σ conditioning | Per-patch map returned by the dataset | Fixes silent bug where every batch received the same constant σ regardless of the sampled noise config |
| Loss | L1 | Sharper output than MSE for natural images |
| Optimiser | Adam, lr = 1e-3 | 15 epochs × 200 steps × batch 16 ≈ 48,000 patches of size 128 × 128 |
| Training device | Intel Arc B390 (XPU) via PyTorch XPU backend | Auto-selected at runtime |
| Export | ONNX, opset 17, dynamic batch/height/width | Used for the latency benchmark and detector experiments |

Data loading uses a reseed hook so forked DataLoader workers do not replay the
same patch sequence.  The exported ONNX graph was checked against PyTorch; the
maximum absolute difference on the benchmark input is `1.12e-3`.

### Evaluation metrics

- **PSNR and SSIM** on display-space RGB in `[0, 1]`.
- **GMSD** (gradient-magnitude similarity deviation), lower is better, as the
  perceptual metric for denoising.
- **Detector agreement**: phone-JPEG detections are the reference; a candidate
  matches when it has the same COCO class and IoU ≥ 0.50.  Agreement is
  per-scene F1, reported as mean and sample standard deviation across scenes.

---

## Results

The numbers below are the latest saved outputs in `src/project2.ipynb`.
`results2.json` stores the subset consumed by the report; rerun the relevant
notebook cells to refresh both after changing the pipeline.

### Demosaicing

Scored against the 2 × 2-block, quarter-resolution averaged-burst reference,
re-mosaicked and demosaiced again:

| Method | PSNR (dB) | SSIM |
| :--- | :---: | :---: |
| Bilinear | 58.04 | 0.9995 |
| MHC (published 5 × 5 kernels) | 57.26 | 0.9993 |

The global scores are nearly identical, so the notebook also displays a
300 × 300 crop (`y = 1800:2100`, `x = 1700:2000`) for bilinear, MHC, and the
2 × 2 averaged-burst reference.  The crop images are written to
`report_figures/fig_crop_bilinear_edge.png`,
`report_figures/fig_crop_mhc_edge.png`, and
`report_figures/fig_crop_texture_detail.png` when that directory exists.
This crop exposes local edge and texture behaviour that global PSNR/SSIM hide.

While adding the regression tests, the compact MHC green-at-R/B cardinal
coefficient was corrected from `4` to `2`; it now reproduces the published
5 × 5 kernels.  The ablation and full-pipeline latency outputs in the notebook
were captured before this one-line correction, so rerun cells 6 and 19 to
refresh those numbers.

### Stage ablation

The ablation runs the noisy high-ISO Bayer data through one variant at a time
and scores the display RGB against the clean averaged ISO-50 reference.  The
table below is the output of cell 6 in `src/project2.ipynb`.

| Pipeline Variant | PSNR (dB) | ΔPSNR vs. Intact (dB) |
| :--- | :---: | :---: |
| Intact Classical ISP (MHC) | 32.40 | — |
| 1. Skip Black Level Subtraction | 11.42 | −20.98 |
| 2. Demosaic: Bilinear (instead of MHC) | 22.20 | −10.20 |
| 3. Move WB After Demosaicing | 32.37 | −0.03 |
| 4. Skip Per-Channel Lens Shading | 22.03 | −10.37 |
| 5. Skip Bilateral Denoising | 37.63 | +5.23 |
| 6. Skip Colour Correction Matrix | 22.46 | −9.94 |
| 7. Gamma Before CCM (non-linear CCM) | 26.56 | −5.83 |

Key findings: black level subtraction, lens shading, demosaicing, and the CCM
are the largest contributors to fidelity.  The classical bilateral denoiser
slightly *hurts* PSNR against the multi-frame average reference (+5.23 dB when
skipped), which motivates the learned replacement.  Moving white balance after
demosaicing is nearly neutral in this run.

### Classical vs. learned denoising

Reference: withheld-half average of 10 aligned frames; `n = 1` test pair per
ISO.  Estimated residual reference noise is `0.0695 ± 0.0001` DN.  Cell 17
produces:

| ISO | Input | PSNR (dB) | SSIM | GMSD ↓ |
| :---: | :--- | :---: | :---: | :---: |
| 50 | Noisy input | 37.52 | 0.9671 | 0.0347 |
| 50 | Classical bilateral | 32.36 | 0.8160 | 0.0318 |
| 50 | Learned DnCNN-style | 35.39 | 0.9609 | 0.0344 |
| 398 | Noisy input | 30.41 | 0.9036 | 0.0896 |
| 398 | Classical bilateral | 31.78 | 0.8729 | 0.0406 |
| 398 | Learned DnCNN-style | 29.57 | 0.8995 | 0.0864 |
| 6399 | Noisy input | 17.40 | 0.4676 | 0.2340 |
| 6399 | Classical bilateral | 18.32 | 0.5090 | 0.2163 |
| 6399 | Learned DnCNN-style | 17.85 | 0.4852 | 0.2121 |

On the high-ISO (6399) pair, both denoisers improve over the noisy input; the
bilateral filter wins PSNR and SSIM, while the learned model wins GMSD.  At
ISO 398 the bilateral filter also wins PSNR/SSIM/GMSD, and at ISO 50 the
denoisers mostly smooth an already-clean reference.  With only one test pair
per ISO these rankings are not statistically robust; repeated scenes/pairs
would be needed before claiming a general advantage.

The notebook also displays a 400 × 400 high-ISO crop
(`y = 1800:2200`, `x = 2300:2700`) with noisy input, ground truth, classical,
and learned outputs, saved as `report_figures/fig_denoise_compare.png`.

### ONNX latency

Measured on ONNX Runtime CPU; the learned stage uses tiled inference
(1024 × 1024 tiles, 64 px overlap).  Cell 18 discards one warm-up run and
times 20 runs; cell 19 times one full-resolution end-to-end pass.

| Measurement | Value |
| :--- | :--- |
| Export format | ONNX (opset 17) |
| PyTorch vs. ORT max difference | `1.12e-3` |
| Learned stage, 1024 × 1024, CPU | 868.96 ± 32.75 ms |
| Full pipeline, 3472 × 4624 (16.05 MP), CPU | 23554.83 ms |
| Learned denoiser share | 21400.03 ms (90.9 %) |
| Demosaic share | 1090.22 ms (4.6 %) |
| Sharpen share | 414.46 ms (1.8 %) |
| Black level + defect repair share | 266.09 ms (1.1 %) |

The learned denoiser dominates runtime; all other ISP stages together account
for under 10 % of the full-resolution pass.  GPU ONNX latency is unavailable
because the ONNX Runtime CUDA provider is not active in this environment;
PyTorch training still used the Intel Arc XPU backend.

### Detector evaluation

A COCO-pretrained `torchvision` Faster R-CNN (ResNet-50 FPN v2) runs at
confidence threshold 0.50 on 11 everyday-object scenes.  Phone JPEG
detections are the reference for agreement.

| Pipeline | Detections | Mean confidence | F1 vs. phone ISP |
| :--- | :---: | :---: | :---: |
| Phone ISP | 127 | 0.762 ± 0.090 | reference |
| Full ISP | 79 | 0.684 ± 0.349 | 0.391 ± 0.341 |
| Minimal RAW | 62 | 0.687 ± 0.352 | 0.411 ± 0.251 |

The full ISP and minimal RAW pipelines find fewer objects than the phone ISP,
and per-scene agreement is low and variable.  Counts alone are not a quality
metric because they include false positives and misses.  A single-scene
ablation over denoise/CCM/gamma/sharpen variants is also printed by cell 22
(backpack scene), but one scene is too small a sample to rank variants.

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
    matplotlib jupyterlab onnxruntime pytest
# Intel Arc XPU (optional — auto-detected at runtime if installed):
#   uv pip install torch==2.14.0+xpu torchvision==0.29.0+xpu \
#       --index-url https://download.pytorch.org/whl/xpu
#   sudo pacman -S level-zero-loader intel-compute-runtime

# 4. Launch notebook
jupyter lab src/project2.ipynb
```

Run all cells in order.  The pipeline is fully self-contained; adjust
`raw_dir`, `CCM`, and the dark/flat-field paths at the top of the relevant
cells to point to your own data.  Cells 6 and 15–22 are the expensive ones:
they load the full burst dataset, train the denoiser, run full-resolution
inference, and evaluate the detector.

---

## Tests

Core-function regression tests live in `test/`.  They do not execute the
DNG-loading or training cells; `test/notebook_core.py` parses
`src/project2.ipynb` with `ast` and loads only the imports, functions,
classes, and literal constants needed by each test.

```bash
source .venv/bin/activate
python -m pytest test -q
```

| File | Coverage |
| :--- | :--- |
| `test/notebook_core.py` | AST loader that extracts the core definitions from the notebook |
| `test/test_demosaicing.py` | Constant-image exactness, compact MHC vs. published 5 × 5 kernels, sampled-value preservation |
| `test/test_isp_stages.py` | Black-level idempotence, same-phase defect fill, WB invertibility, Bayer-mask partition |
| `test/test_denoiser.py` | Poisson-Gaussian sampler, σ normalisation, per-patch σ, output range, tiled inference, required noise level |
| `test/test_metrics.py` | GMSD identities, perfect-match triplet scores, detector agreement rules |

Current status: **19 passed**.

---

## Commit history

| Hash | Message |
| :--- | :--- |
| `752cd43` | Bug fixes |
| `d32cbdb` | Added results2.json and added cell to calculate PSNR for demosaicing |
| `5d53769` | Jupyter notebook didn't save. |
| `36b2daf` | Added detector, fixed the function for detecting stuck pixels. Lots of crashes, added try/except wrappers. |
| `450a3d5` | Added ONNX denoiser residuals |
