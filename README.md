# EE513 — Image Signal Processing Pipeline (Project 2)

A from-scratch ISP and learned denoiser built on a 60-frame RAW DNG burst
dataset captured at three ISO levels (50, 398, 6399) with a 5.43 mm focal
length lens.  The pipeline lives in `src/project2.ipynb`, the measurements are
recorded in `results2.json`, and the written report is `report.tex`.

- Repository: <https://github.com/cassgwynette/EE513_ISP>
- Demo video: <https://github.com/cassgwynette/EE513_ISP/blob/main/demo/demo.mp4>
- Submission PDF: [`submission.pdf`](submission.pdf) (report, statement, resume line)
- One command: `./reproduce.sh` (`./reproduce.sh --check` for the fast tests)

---

## Problem

Camera sensors record raw photon counts as a Bayer-pattern mosaic corrupted
by Poisson shot noise and Gaussian read noise.  Turning that into a clean,
colour-correct sRGB image requires a sequence of carefully ordered operations
whose relative importance is not obvious.  This project:

1. Implements the classical ISP stages from scratch (NumPy/SciPy) and measures
   the PSNR contribution of each stage via ablation.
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

The core ISP math is implemented from scratch; OpenCV is used for burst
alignment, the independent published-kernel MHC scoring reference, and
Gaussian smoothing of the flat-field gain map.  The demosaic-scoring cell uses
the published MHC 5 × 5 kernels as an independent reference, and the compact
`demosaic_mhc()` used by the ISP pipeline is regression-tested against those
kernels.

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
maximum absolute difference on the benchmark input is `4.62e-4`.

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
`results2.json` records the measurements; the report consumes a subset of
them.  Rerun the relevant notebook cells to refresh both after changing the
pipeline.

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
Because the reference is itself a 2 × 2-block view and each full-resolution
demosaic is block-averaged before scoring, bilinear is structurally favoured
(it approximately inverts the block average), so the ranking is a sanity check
on the reference rather than evidence that bilinear reconstructs detail better.

While adding the regression tests, the compact MHC green-at-R/B cardinal
coefficient was corrected from `4` to `2`; it now reproduces the published
5 × 5 kernels.  The results below are from the full notebook run after that
correction, so the ablation and latency tables are current.

### Stage ablation

The ablation runs the noisy high-ISO Bayer data through one variant at a time
and scores the display RGB against the clean averaged ISO-50 reference.  The
table below is the output of cell 6 in `src/project2.ipynb`.

| Pipeline Variant | PSNR (dB) | ΔPSNR vs. Intact (dB) |
| :--- | :---: | :---: |
| Intact Classical ISP (MHC) | 43.65 | — |
| 1. Skip Black Level Subtraction | 11.76 | −31.89 |
| 2. Demosaic: Bilinear (instead of MHC) | 43.07 | −0.58 |
| 3. Move WB After Demosaicing | 42.69 | −0.96 |
| 4. Skip Per-Channel Lens Shading | 23.04 | −20.61 |
| 5. Skip Bilateral Denoising | 39.64 | −4.02 |
| 6. Skip Colour Correction Matrix | 31.25 | −12.40 |
| 7. Gamma Before CCM (non-linear CCM) | 28.29 | −15.36 |

Key findings: black level subtraction, lens shading, the CCM, and the
gamma-before-CCM ordering are the largest contributors to fidelity.  The
classical bilateral denoiser now improves PSNR by 4.02 dB (skipping it costs
4.02 dB), so it is no longer a net loss against this reference.  Bilinear
instead of MHC and moving white balance after demosaicing are nearly neutral
in this run.

### Classical vs. learned denoising

Reference: withheld-half average of 10 aligned frames; `n = 1` test pair per
ISO.  The notebook does not estimate the residual noise left in this reference,
so `results2.json` records that field as `null`; the Project 1 sensor
characterisation (conversion gain `0.0695 ± 0.0001` DN/e, read noise
`6.94 ± 0.44` e) is context, not a residual-noise measurement for this average.
Cell 17 produces:

| ISO | Input | PSNR (dB) | SSIM | GMSD ↓ |
| :---: | :--- | :---: | :---: | :---: |
| 50 | Noisy input | 39.46 | 0.9279 | 0.0331 |
| 50 | Classical bilateral | 42.97 | 0.9794 | 0.0361 |
| 50 | Learned DnCNN-style | 32.01 | 0.9083 | 0.0641 |
| 398 | Noisy input | 32.00 | 0.7212 | 0.0908 |
| 398 | Classical bilateral | 37.55 | 0.9215 | 0.0421 |
| 398 | Learned DnCNN-style | 30.54 | 0.7482 | 0.1027 |
| 6399 | Noisy input | 17.54 | 0.2665 | 0.2327 |
| 6399 | Classical bilateral | 18.72 | 0.3352 | 0.2103 |
| 6399 | Learned DnCNN-style | 18.13 | 0.2763 | 0.2186 |

At every ISO the classical bilateral filter beats the learned model on PSNR,
SSIM, and GMSD.  At ISO 6399 both denoisers improve over the noisy input, but
the learned model trails the classical baseline (18.13 vs. 18.72 dB, 0.2763 vs.
0.3352 SSIM, 0.2186 vs. 0.2103 GMSD).  At ISO 50 the noisy input already has
the best GMSD because the reference is clean and both denoisers smooth it; at
ISO 398 the bilateral filter is clearly better than the learned model on all
three metrics.  With only one test pair per ISO these rankings are not
statistically robust; repeated scenes/pairs would be needed before claiming a
general advantage.

The notebook displays a 400 × 400 high-ISO crop
(`y = 1800:2200`, `x = 2300:2700`) with noisy input, ground truth, classical,
and learned outputs.  The report uses `report_figures/fig_denoise_compare.png`;
that saved file predates the current cell and is not rewritten by the notebook.

The required failure case is the 100 × 100 sub-crop in
`report_figures/fig_denoise_failure.png`.  The auxiliary plotting step that
produced it is not included in the repository, so the saved crop and its
metrics below cannot be regenerated from the current notebook.  The learned model keeps noise-like
texture where the 10-frame reference is smooth: its mean gradient energy is
`0.0994`, versus `0.0436` for the reference and `0.1103` for the noisy input,
and its mean absolute difference from the reference is `0.0539`.  In other
words, it fabricates texture in this crop rather than recovering detail.  The
crop is a single measurement, so its uncertainty is `null`.

### ONNX latency

Measured on ONNX Runtime CPU; the learned stage uses tiled inference
(1024 × 1024 tiles, 64 px overlap).  Cell 18 discards one warm-up run and
times 20 runs; cell 19 times one full-resolution end-to-end pass.

| Measurement | Value |
| :--- | :--- |
| Export format | ONNX (opset 17) |
| PyTorch vs. ORT max difference | `4.62e-4` |
| Learned stage, 1024 × 1024, CPU | 2094.06 ± 117.38 ms |
| Full pipeline, 3472 × 4624 (16.05 MP), CPU | 57236.55 ms |
| Learned denoiser share | 50538.08 ms (88.3 %) |
| Demosaic share | 3436.54 ms (6.0 %) |
| Sharpen share | 1262.81 ms (2.2 %) |
| Black level + defect repair share | 803.42 ms (1.4 %) |

The learned denoiser dominates runtime; all other ISP stages together account
for about 12 % of the full-resolution pass.  GPU ONNX latency is unavailable
because the ONNX Runtime CUDA provider is not active in this environment;
PyTorch training still used the Intel Arc XPU backend.

### Detector evaluation

A COCO-pretrained `torchvision` Faster R-CNN (ResNet-50 FPN v2) runs at
confidence threshold 0.50 on 11 everyday-object scenes.  Phone JPEG
detections are the reference for agreement.

| Pipeline | Detections | Mean confidence | F1 vs. phone ISP |
| :--- | :---: | :---: | :---: |
| Phone ISP | 127 | 0.762 ± 0.090 | reference |
| Full ISP | 100 | 0.803 ± 0.144 | 0.561 ± 0.226 |
| Minimal RAW | 60 | 0.770 ± 0.120 | 0.413 ± 0.231 |

The full ISP and minimal RAW pipelines find fewer objects than the phone ISP,
and per-scene agreement is low and variable.  Counts alone are not a quality
metric because they include false positives and misses.  A single-scene
ablation over six minimal/full-pipeline variants is also printed by cell 22
(backpack scene); its full-ISP F1 is 0.182, far below the 0.561 aggregate, so
one scene is too small a sample to rank variants.

---

## Reproduction

```bash
git clone https://github.com/cassgwynette/EE513_ISP.git
cd EE513_ISP
./reproduce.sh          # tests + full notebook execution
./reproduce.sh --check  # fast core-function tests only
```

Environment: Python 3.12 with `numpy`, `scipy`, `scikit-image`,
`opencv-contrib-python`, `rawpy`, `exifread`, `matplotlib`, `jupyterlab`,
`nbconvert`, `torch`, `torchvision`, `onnxruntime`, and `pytest`.  For example:

```bash
uv venv .venv --python 3.12
source .venv/bin/activate
uv pip install torch==2.14.0 torchvision==0.29.0 \
    numpy scipy scikit-image opencv-contrib-python rawpy exifread \
    matplotlib jupyterlab nbconvert onnxruntime pytest
# Intel Arc XPU (optional; torch/torchvision +xpu builds):
#   uv pip install torch==2.14.0+xpu torchvision==0.29.0+xpu \
#       --index-url https://download.pytorch.org/whl/xpu
```

`reproduce.sh` auto-selects `../.venv/bin/python` when present, checks the
required packages, runs `pytest`, and then executes `src/project2.ipynb` in
place.  The demosaic and detector cells write their fields into
`results2.json` and the demosaic cell refreshes the three crop figures in
`report_figures/`; the ablation, denoising, and latency cells print their
values, which are reconciled into `results2.json` by hand.  The full run needs
the external RAW data under `/home/cassandra/ImageProcessing/EE512/`
(`Bursts/`, `DarkFrames/`, `FlatFields/`, `ColorChart/`, `EverdayObjects/`);
if your data lives elsewhere, update the absolute path constants at the top of
the relevant notebook cells.  Cells 6 and 15–22 are the expensive ones: they
load the full burst dataset, train the denoiser, run full-resolution inference,
and evaluate the detector.

To build the written artifacts:

```bash
tectonic report.tex
tectonic statement.tex
tectonic resume_line.tex
pdfunite report.pdf statement.pdf resume_line.pdf submission.pdf
```

`report.pdf` is 5 pages; `statement.pdf` is one page; `submission.pdf` is the
combined submission with the repository and video URLs on its first page.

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

## Submission artifacts

| Artifact | Location |
| :--- | :--- |
| Report (5 pages) | `report.tex`, `report.pdf` |
| Decisions and verification statement (1 page) | `statement.tex`, `statement.pdf` |
| Resume line | `resume_line.tex`, `resume_line.pdf` |
| Combined submission PDF | `submission.pdf` |
| Demo video (3:44) | `demo/demo.mp4` |
| Measurements | `results2.json` |
| Core-function tests | `test/` |

The demo is a captioned walkthrough assembled from the measured notebook
artifacts; it is not a live screen recording.  The combined PDF carries the
repository and video URLs on its first page.

---

## Commit history

| Hash | Date | Message |
| :--- | :--- | :--- |
| `e898954` | 2026-12-05 | Added new measured detector values to `results2.json`; reran the notebook. |
| `a51abb8` | 2026-12-01 | Added test functions. |
| `752cd43` | 2026-12-01 | Bug fixes |
| `d32cbdb` | 2026-11-29 | Added results2.json and added cell to calculate PSNR for demosaicing |
| `5d53769` | 2026-11-29 | Jupyter notebook didnt save. |
| `36b2daf` | 2026-11-29 | Added detector, fixed the function for detecting stuck pixels. Lots of crashes, added try/except wrappers. |
| `450a3d5` | 2026-11-29 | Added ONNX denoiser residuals |
| `256b7a0` | 2026-11-29 | Added ONNX stage. Found an error in the pipeline where fixing the stuck pixels takes up most of the runtime. |
| `7df35f8` | 2026-11-28 | Changed how the data is held back from the training in order to compare results across different noise levels. |
| `4430c0b` | 2026-11-28 | Added readme, updated training function to use GPU. Fixed bugs in pipeline. |
| `126e76e` | 2026-11-28 | Added learned denoiser using 1 clean image from lowest ISO. |
| `1828811` | 2026-11-27 | Added project 2 jupyter notebook (started tracking changes) |
| `18dd1cb` | 2026-11-27 | Initial commit |

The tracked history covers 27 November–5 December 2026 (13 commits).  It does
not visibly span four calendar weeks; earlier work was not committed and cannot
be reconstructed honestly.
