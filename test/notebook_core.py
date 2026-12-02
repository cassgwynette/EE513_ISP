"""Load pure core definitions out of ``src/project2.ipynb``.

The notebook mixes reusable function/class definitions with heavyweight demo
code (DNG loading, training, full-frame ISP runs).  Executing a whole cell
would require the original burst data and would take minutes.  This module
parses selected cells with :mod:`ast` and executes only imports, function
definitions, class definitions, and literal constant assignments, which is
enough to exercise the core implementations in isolation.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = REPO_ROOT / "src" / "project2.ipynb"

_KEEP_NODES = (
    ast.FunctionDef,
    ast.AsyncFunctionDef,
    ast.ClassDef,
    ast.Import,
    ast.ImportFrom,
)


def _is_literal_assignment(node: ast.Assign) -> bool:
  try:
    ast.literal_eval(node.value)
  except (ValueError, SyntaxError):
    return False
  return True


def load_core(cell_indices: list[int], extra_globals: dict | None = None) -> dict:
  """Return a namespace with definitions extracted from the given cells."""
  notebook = json.loads(NOTEBOOK_PATH.read_text())
  namespace: dict = {"__name__": "project2_notebook_core"}
  if extra_globals:
    namespace.update(extra_globals)

  for cell_index in cell_indices:
    source = "".join(notebook["cells"][cell_index]["source"])
    filename = f"<project2.ipynb cell {cell_index}>"
    tree = ast.parse(source, filename=filename)
    body = [
        node
        for node in tree.body
        if isinstance(node, _KEEP_NODES)
        or (isinstance(node, ast.Assign) and _is_literal_assignment(node))
    ]
    module = ast.Module(body=body, type_ignores=[])
    ast.fix_missing_locations(module)
    exec(compile(module, filename, "exec"), namespace)

  return namespace


def load_isp_defs() -> dict:
  """Black level, WB, demosaicing, bilateral denoise, and ISP runner defs."""
  return load_core([4])


def load_demosaic_scoring_defs() -> dict:
  """Adds the published-kernel MHC reference used by the scoring cell."""
  import numpy as np

  k_g = np.array([
      [0, 0, -1, 0, 0],
      [0, 0, 2, 0, 0],
      [-1, 2, 4, 2, -1],
      [0, 0, 2, 0, 0],
      [0, 0, -1, 0, 0],
  ], dtype=np.float64) / 8.0
  k_h = np.array([
      [0, 0, 0.5, 0, 0],
      [0, -1, 0, -1, 0],
      [-1, 4, 5, 4, -1],
      [0, -1, 0, -1, 0],
      [0, 0, 0.5, 0, 0],
  ], dtype=np.float64) / 8.0
  k_d = np.array([
      [0, 0, -1.5, 0, 0],
      [0, 2, 0, 2, 0],
      [-1.5, 0, 6, 0, -1.5],
      [0, 2, 0, 2, 0],
      [0, 0, -1.5, 0, 0],
  ], dtype=np.float64) / 8.0

  return load_core(
      [4, 7],
      extra_globals={
          "pattern": np.array([[0, 1], [3, 2]], dtype=np.intp),
          "k_g": k_g,
          "k_h": k_h,
          "k_v": k_h.T,
          "k_d": k_d,
      },
  )


def load_denoiser_defs() -> dict:
  """Poisson-Gaussian dataset/sampler plus the residual network definition."""
  return load_core([9, 10])


def load_learned_denoise_defs() -> dict:
  """Adds device selection and tiled learned inference."""
  return load_core([9, 10, 12, 13])


def load_metrics_defs() -> dict:
  """PSNR/SSIM/GMSD helpers from the evaluation cells."""
  return load_core([11])


def load_detector_defs() -> dict:
  """Detection-to-reference agreement helper."""
  return load_core([20])
