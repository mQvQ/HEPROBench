"""Checks of the installed environment that the other tests do not reach.

The method code imports torchvision before pyvips. Both bundle image libraries
(libjpeg, libtiff), and an installation in which they clash fails only when a
method starts training. A PyTorch build for a newer CUDA version than the driver
supports runs every CPU test and fails on the GPU.
"""
from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys

import pytest

LOAD_ORDER = """
import tempfile, pathlib
import numpy as np
import torchvision  # noqa: F401  (imported first, as in the method code)
import pyvips
image = pyvips.Image.new_from_array((np.arange(64 * 64 * 3) % 256).astype(np.uint8).reshape(64, 64, 3))
with tempfile.TemporaryDirectory() as tmp:
    for ext in ("tif", "png", "jpg"):
        path = str(pathlib.Path(tmp) / f"x.{ext}")
        image.write_to_file(path)
        assert pyvips.Image.new_from_file(path).width == 64
print("ok", pyvips.version(0), pyvips.version(1))
"""


def test_pyvips_loads_after_torchvision():
    if importlib.util.find_spec("pyvips") is None or importlib.util.find_spec("torchvision") is None:
        pytest.skip("pyvips or torchvision not installed (requirements-full.txt)")
    result = subprocess.run([sys.executable, "-c", LOAD_ORDER], capture_output=True, text=True)
    assert result.returncode == 0, (
        "pyvips does not work in this environment (imported after torchvision, as in "
        "the method code; see Installation in README.md):\n" + result.stderr[-2000:]
    )


def test_pytorch_sees_the_gpu_when_a_driver_is_present():
    if shutil.which("nvidia-smi") is None:
        pytest.skip("no NVIDIA driver on this machine")
    if os.environ.get("CUDA_VISIBLE_DEVICES", None) in ("", "-1"):
        pytest.skip("GPUs hidden by CUDA_VISIBLE_DEVICES")
    if subprocess.run(["nvidia-smi", "-L"], capture_output=True).returncode != 0:
        pytest.skip("nvidia-smi lists no GPU")
    import torch

    assert torch.cuda.is_available(), (
        f"An NVIDIA driver is present, but PyTorch {torch.__version__} cannot use it; "
        "install the PyTorch build for the driver's CUDA version (README.md, Installation)."
    )
