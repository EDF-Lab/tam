"""Draws every slide: run from the repository root, ``python slides/make_slides.py``."""
import subprocess
import sys
from pathlib import Path

for script in sorted(Path(__file__).resolve().parent.glob("*_slide.py")):
    subprocess.run([sys.executable, f"slides/{script.name}"], check=True)
