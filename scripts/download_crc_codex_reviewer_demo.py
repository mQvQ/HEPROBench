#!/usr/bin/env python3
"""Former name of `scripts/download_crc_codex_demo.py`; kept so that existing commands keep working."""
import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).with_name("download_crc_codex_demo.py")), run_name="__main__")
