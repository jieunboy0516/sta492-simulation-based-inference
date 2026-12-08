"""Compatibility entry point for the original published run. See README for individual experiments."""
from pathlib import Path
import runpy
import sys

if __name__ == "__main__":
    original = Path(__file__).resolve().parent / "misspecification/original_run"
    sys.path.insert(0, str(original))
    runpy.run_path(str(original / "run.py"), run_name="__main__")
