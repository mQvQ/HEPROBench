#!/usr/bin/env python3
"""Download the CRC-CODEX demo data to data/crc_codex_demo/ and check every file.

python scripts/download_crc_codex_demo.py               download, unpack and verify
python scripts/download_crc_codex_demo.py --verify DIR  only verify an unpacked copy
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import tarfile
from pathlib import Path


REPO_ID = "u3011706/HEPROBench-CRC-CODEX-demo"
REVISION = "346db0ee655a0ed9caa39bb46986d74b03e24d16"
ARCHIVE = "heprobench_crc_codex_demo_v2.tar.gz"
ARCHIVE_SHA256 = "626bd726411332afb0f36713358f3585ab70c9669918bca0c736cea3ca935dfd"
ARCHIVE_TOP = "heprobench_crc_codex_demo_v2"
DEFAULT_TARGET = Path(__file__).resolve().parents[1] / "data" / "crc_codex_demo"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify(root: Path) -> int:
    """Compare every file listed in SHA256SUMS; return the number of files checked."""
    manifest = root / "SHA256SUMS"
    if not manifest.is_file():
        raise FileNotFoundError(manifest)
    checked = 0
    for line in manifest.read_text(encoding="utf-8").splitlines():
        expected, relative = line.split("  ", 1)
        path = root / relative
        if not path.is_file():
            raise FileNotFoundError(path)
        observed = _sha256(path)
        if observed != expected:
            raise ValueError(f"Checksum mismatch for {relative}: {observed} != {expected}")
        checked += 1
    return checked


def _download(target: Path) -> None:
    if target.exists():
        raise SystemExit(f"{target} already exists; remove it first, or check it with --verify {target}")
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise SystemExit("huggingface-hub is required; install requirements-full.txt") from exc
    archive = Path(hf_hub_download(repo_id=REPO_ID, filename=ARCHIVE, repo_type="dataset", revision=REVISION,
                                   token=False))
    observed = _sha256(archive)
    if observed != ARCHIVE_SHA256:
        raise ValueError(f"Checksum mismatch for {ARCHIVE}: {observed} != {ARCHIVE_SHA256}")

    target.parent.mkdir(parents=True, exist_ok=True)
    staging = target.parent / f".{ARCHIVE_TOP}.unpack"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir()
    base = staging.resolve()
    with tarfile.open(archive) as tar:
        for member in tar.getmembers():
            destination = (base / member.name).resolve()
            if destination != base and base not in destination.parents:
                raise ValueError(f"Unsafe path in archive: {member.name}")
            if not (member.isfile() or member.isdir()):
                raise ValueError(f"Unsupported archive member: {member.name}")
        tar.extractall(base)
    (staging / ARCHIVE_TOP).rename(target)
    staging.rmdir()


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and verify the CRC-CODEX demo data")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_TARGET, help="Where to unpack the data")
    parser.add_argument("--verify", type=Path, default=None, metavar="DIR",
                        help="Only verify an unpacked copy against its SHA256SUMS")
    parser.add_argument("--regions", action="store_true", help=argparse.SUPPRESS)  # accepted for compatibility
    args = parser.parse_args()

    if args.verify is not None:
        root = args.verify.expanduser().resolve()
        print(f"Verified {_verify(root)} files at {root}")
        return
    target = args.output_dir.expanduser().resolve()
    _download(target)
    print(f"Verified {_verify(target)} files at {target}")
    print(f"Hugging Face dataset {REPO_ID}, revision {REVISION}")


if __name__ == "__main__":
    main()
