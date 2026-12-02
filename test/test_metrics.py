"""Regression tests for PSNR/SSIM/GMSD and detector-agreement helpers."""

import numpy as np
import pytest

from notebook_core import load_detector_defs, load_metrics_defs

torch = pytest.importorskip("torch")


@pytest.fixture(scope="module")
def metrics():
  return load_metrics_defs()


def test_gmsd_is_zero_for_identical_images(metrics):
  rng = np.random.default_rng(11)
  ref = rng.random((48, 64, 3)).astype(np.float32)

  assert metrics["gmsd"](ref, ref) == pytest.approx(0.0, abs=1e-12)


def test_gmsd_is_symmetric(metrics):
  rng = np.random.default_rng(12)
  ref = rng.random((48, 64, 3)).astype(np.float32)
  pred = np.clip(ref + rng.normal(0.0, 0.05, ref.shape), 0.0, 1.0).astype(np.float32)

  forward = metrics["gmsd"](ref, pred)
  reverse = metrics["gmsd"](pred, ref)
  assert forward == pytest.approx(reverse, rel=1e-12, abs=1e-12)


def test_evaluate_triplet_perfect_match(metrics):
  rng = np.random.default_rng(13)
  ref = rng.random((32, 32, 3)).astype(np.float32)

  with np.errstate(divide="ignore"):
    result = metrics["evaluate_triplet"](
        ref, ref, ref, ref, perceptual_fn=metrics["gmsd"]
    )

  assert set(result) == {"Noisy Input", "Classical Denoiser", "Learned Denoiser"}
  for scores in result.values():
    assert np.isinf(scores["PSNR"])
    assert scores["SSIM"] == pytest.approx(1.0)
    assert scores["Perceptual"] == pytest.approx(0.0, abs=1e-12)


def test_agreement_perfect_match_and_empty_cases():
  defs = load_detector_defs()
  agree = defs["compute_agreement_against_reference"]

  boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0], [20.0, 20.0, 30.0, 30.0]])
  labels = torch.tensor([1, 2])
  detection = {"boxes": boxes, "labels": labels}

  perfect = agree(detection, detection)
  assert perfect["tp"] == 2
  assert perfect["precision"] == pytest.approx(1.0)
  assert perfect["recall"] == pytest.approx(1.0)
  assert perfect["f1"] == pytest.approx(1.0)
  assert perfect["mean_iou"] == pytest.approx(1.0)

  empty = {"boxes": torch.empty((0, 4)), "labels": torch.empty((0,), dtype=torch.int64)}
  both_empty = agree(empty, empty)
  assert both_empty["f1"] == pytest.approx(1.0)

  one_empty = agree(detection, empty)
  assert one_empty["tp"] == 0
  assert one_empty["f1"] == pytest.approx(0.0)


def test_agreement_requires_same_class_and_iou_threshold():
  defs = load_detector_defs()
  agree = defs["compute_agreement_against_reference"]

  ref = {
      "boxes": torch.tensor([[0.0, 0.0, 10.0, 10.0]]),
      "labels": torch.tensor([1]),
  }
  wrong_class = {
      "boxes": torch.tensor([[0.0, 0.0, 10.0, 10.0]]),
      "labels": torch.tensor([2]),
  }
  shifted = {
      "boxes": torch.tensor([[50.0, 50.0, 60.0, 60.0]]),
      "labels": torch.tensor([1]),
  }

  assert agree(ref, wrong_class)["tp"] == 0
  assert agree(ref, shifted)["tp"] == 0
