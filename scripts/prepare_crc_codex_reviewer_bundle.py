#!/usr/bin/env python3
"""Former name of `scripts/prepare_crc_codex_demo_patches.py`; kept so that existing commands keep working."""
import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).with_name("prepare_crc_codex_demo_patches.py")), run_name="__main__")
