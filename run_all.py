#!/usr/bin/env python3
"""Run the EE 513 Project 2 checks and, optionally, the full notebook.

Examples:
    python run_all.py            # dependency check + tests + full notebook run
    python run_all.py --check    # dependency check + fast core-function tests
    python run_all.py --help
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NOTEBOOK = ROOT / "src" / "project2.ipynb"
TEST_DIR = ROOT / "test"
REQUIREMENTS = ROOT / "requirements.txt"

# Map the package names used in requirements.txt to their import names.
DEPENDENCIES = {
    "numpy": "numpy",
    "scipy": "scipy",
    "matplotlib": "matplotlib",
    "pillow": "PIL",
    "scikit-image": "skimage",
    "opencv-contrib-python": "cv2",
    "rawpy": "rawpy",
    "exifread": "exifread",
    "jupyterlab": "jupyterlab",
    "nbconvert": "nbconvert",
    "ipykernel": "ipykernel",
    "torch": "torch",
    "torchvision": "torchvision",
    "onnx": "onnx",
    "onnxscript": "onnxscript",
    "onnxruntime": "onnxruntime",
    "pytest": "pytest",
}

# The notebook loads its data from a fixed absolute path.  Override this with
# EE513_DATA_DIR when the burst data lives somewhere else.
DEFAULT_DATA_DIR = ROOT.parent
DATA_SUBDIRS = ("Bursts", "DarkFrames", "FlatFields", "ColorChart", "EverdayObjects")


def venv_python() -> Path | None:
    """Return ../.venv/bin/python (or the Windows equivalent) when present."""
    candidates = (
        ROOT.parent / ".venv" / "bin" / "python",
        ROOT.parent / ".venv" / "Scripts" / "python.exe",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def choose_python() -> Path:
    """Use $PYTHON, then an adjacent .venv, then the current interpreter."""
    env_python = os.environ.get("PYTHON")
    if env_python:
        return Path(env_python).expanduser()
    return venv_python() or Path(sys.executable)


def run(command: list[str], *, cwd: Path = ROOT) -> None:
    print(f"\n$ {' '.join(command)}", flush=True)
    subprocess.run(command, cwd=cwd, check=True)


def check_dependencies(python: Path) -> None:
    """Check imports with the selected interpreter, not necessarily this one."""
    script = (
        "import importlib.util, sys\n"
        "missing = [name for name in sys.argv[1:] "
        "if importlib.util.find_spec(name) is None]\n"
        "if missing:\n"
        "    print('Missing packages: ' + ', '.join(sorted(missing)))\n"
        "    sys.exit(1)\n"
    )
    print("Checking dependencies...", flush=True)
    proc = subprocess.run(
        [str(python), "-c", script, *DEPENDENCIES.values()],
        cwd=ROOT,
        text=True,
    )
    if proc.returncode != 0:
        print(
            "\nInstall the project dependencies with:\n"
            f"  {python} -m pip install -r {REQUIREMENTS}",
            file=sys.stderr,
        )
        raise SystemExit(proc.returncode)
    print("Dependencies: OK", flush=True)


def check_data_dir() -> Path:
    """Resolve the external data directory and verify the expected folders."""
    data_dir = Path(os.environ.get("EE513_DATA_DIR", DEFAULT_DATA_DIR)).expanduser()
    missing = [name for name in DATA_SUBDIRS if not (data_dir / name).is_dir()]
    if missing:
        print(
            "Data directory is incomplete or not found:\n"
            f"  {data_dir}\n"
            f"  missing: {', '.join(missing)}\n\n"
            "Set EE513_DATA_DIR to the folder that contains Bursts/, "
            "DarkFrames/, FlatFields/, ColorChart/, and EverdayObjects/.",
            file=sys.stderr,
        )
        raise SystemExit(1)
    return data_dir


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Run the Project 2 tests and, unless --check is given, execute "
            "src/project2.ipynb in place."
        )
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="run only the dependency check and fast core-function tests",
    )
    parser.add_argument(
        "--python",
        type=Path,
        help="interpreter to use (default: $PYTHON, ../.venv/bin/python, or this Python)",
    )
    args = parser.parse_args()

    python = (args.python or choose_python()).expanduser()
    if not python.exists():
        parser.error(f"interpreter not found: {python}")

    print(f"Repository: {ROOT}")
    print(f"Python:     {python}")

    check_dependencies(python)
    run([str(python), "-m", "pytest", str(TEST_DIR), "-q"])

    if args.check:
        print("\nChecks passed.")
        return 0

    data_dir = check_data_dir()
    print(f"Data:       {data_dir}")

    run(
        [
            str(python),
            "-m",
            "jupyter",
            "nbconvert",
            "--to",
            "notebook",
            "--execute",
            "--inplace",
            "--ExecutePreprocessor.timeout=7200",
            str(NOTEBOOK),
        ]
    )

    print(
        "\nNotebook executed. "
        "results2.json and report_figures/ have been refreshed."
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        raise SystemExit(130)
