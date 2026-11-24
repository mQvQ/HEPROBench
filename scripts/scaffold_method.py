#!/usr/bin/env python3
"""Create the files of a new method: runner, registry entry and experiment configuration.

The runner is a copy of examples/new_method/runner.py (a per-channel linear
regression from H&E RGB values), so the new method runs end to end at once;
its train() and infer() bodies are then replaced by calls into the method's
own code (docs/add_method.md). The experiment configuration points at a
dataset in the HEPROBench data format, by default the CRC-CODEX demo bundle.

Example:
    python scripts/scaffold_method.py my_unet
    python -m heprobench train --config configs/crc_codex_demo/my_unet.json --dry-run
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "examples" / "new_method" / "runner.py"
NAME_PATTERN = re.compile(r"^[a-z][a-z0-9_]*$")


def _absolute(path: Path) -> Path:
    """Absolute path without resolving symbolic links (a linked data/crc_codex_demo keeps its name)."""
    return Path(os.path.abspath(path.expanduser()))


def _relative(target: Path, start: Path) -> str:
    return Path(os.path.relpath(_absolute(target), _absolute(start))).as_posix()


def _repo_path(path: Path) -> str:
    """Path relative to the repository root, or absolute outside it."""
    path = _absolute(path)
    return _relative(path, ROOT) if path.is_relative_to(_absolute(ROOT)) else str(path)


def _registered_names() -> set[str]:
    sys.path.insert(0, str(ROOT))
    try:
        from heprobench.registry import load_method_registry
    finally:
        sys.path.pop(0)
    names: set[str] = set()
    for spec in load_method_registry().values():
        names.add(spec.name)
        names.update(getattr(spec, "aliases", ()) or ())
    return names


def _runner_source(name: str) -> str:
    text = TEMPLATE.read_text(encoding="utf-8")
    header = (
        f'"""Runner of the method `{name}` (created from examples/new_method/runner.py).\n\n'
        "It still trains and applies the per-channel linear regression of the template.\n"
        "Replace the bodies of train() and infer() with calls into the method's own code;\n"
        "keep the configuration it reads and the HDF5 predictions it writes (docs/add_method.md).\n"
        '"""'
    )
    text = re.sub(r'^#!/usr/bin/env python3\n""".*?"""', "#!/usr/bin/env python3\n" + header, text, count=1, flags=re.S)
    return text.replace('"method": "linear_rgb"', f'"method": "{name}"')


def scaffold(
    name: str,
    *,
    dest: Path,
    config: Path,
    data_root: Path,
    display_name: str | None = None,
    paradigm: str = "dense_regression",
    device: str = "cuda:0",
    run_dir: Path | None = None,
    force: bool = False,
) -> dict[str, str]:
    if not NAME_PATTERN.match(name):
        raise ValueError(f"Method name {name!r} must be lower case letters, digits and underscores, starting with a letter")
    if name in _registered_names():
        raise ValueError(f"Method name {name!r} is already registered (python -m heprobench list-methods)")
    data_root = _absolute(data_root)
    for required in ("channel_names.json", "splits"):
        if not (data_root / required).exists():
            raise FileNotFoundError(f"{data_root / required} not found; is {data_root} a dataset in the HEPROBench format?")
    runner, registry = dest / "runner.py", dest / "registry.json"
    for path in (runner, registry, config):
        if path.exists() and not force:
            raise FileExistsError(f"{path} exists; pass --force to overwrite")

    dest.mkdir(parents=True, exist_ok=True)
    runner.write_text(_runner_source(name), encoding="utf-8")
    runner.chmod(0o755)
    registry.write_text(json.dumps({
        "schema_version": "heprobench_method_registry_v1",
        "methods": {name: {
            "display_name": display_name or name,
            "paradigm": paradigm,
            "aliases": [],
            "tasks": {"train": {"entrypoint": "runner.py"}, "infer": {"entrypoint": "runner.py"}},
        }},
    }, indent=2) + "\n", encoding="utf-8")

    config_dir = _absolute(config.parent)
    config_dir.mkdir(parents=True, exist_ok=True)
    rel = lambda path: _relative(path, config_dir)  # noqa: E731
    data = {
        "root_dir": rel(data_root),
        "csv_path": rel(data_root / "splits") + "/{split}.csv",
        "channel_names_file": rel(data_root / "channel_names.json"),
    }
    if (data_root / "channel_stats.json").exists():
        data["channel_stats_path"] = rel(data_root / "channel_stats.json")
    cell = {"enabled": (data_root / "cell_annotations.csv").exists()}
    if cell["enabled"]:
        cell["annotations_csv"] = rel(data_root / "cell_annotations.csv")
    gating = data_root / "gating_valid_markers.json"
    if gating.exists():
        cell["classification_markers"] = json.loads(gating.read_text(encoding="utf-8"))
    experiment = {
        "schema_version": "heprobench_experiment_v1",
        "method": {"name": name, "registry": rel(registry)},
        "data": data,
        "train": {"seed": 0},
        "inference": {"splits": ["valid", "test"]},
        "evaluation": {"split": "test", "cell": cell},
        "runtime": {"device": device},
        "output": {"run_dir": rel(run_dir or ROOT / "outputs" / data_root.name / name)},
    }
    config.write_text(json.dumps(experiment, indent=2) + "\n", encoding="utf-8")
    return {"runner": str(runner), "registry": str(registry), "config": str(config)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name", help="Method name used in configurations, e.g. my_unet")
    parser.add_argument("--dest", type=Path, default=None, help="Method directory (default: methods/<name>)")
    parser.add_argument("--config", type=Path, default=None,
                        help="Experiment configuration to write (default: configs/<dataset>/<name>.json)")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data" / "crc_codex_demo",
                        help="Dataset in the HEPROBench format (default: the CRC-CODEX demo bundle)")
    parser.add_argument("--display-name", default=None)
    parser.add_argument("--paradigm", default="dense_regression")
    parser.add_argument("--device", default="cuda:0", help="runtime.device written to the configuration")
    parser.add_argument("--run-dir", type=Path, default=None, help="Output directory (default: outputs/<dataset>/<name>)")
    parser.add_argument("--force", action="store_true", help="Overwrite existing files")
    args = parser.parse_args()
    dest = args.dest or ROOT / "methods" / args.name
    config = args.config or ROOT / "configs" / _absolute(args.data_root).name / f"{args.name}.json"
    written = scaffold(args.name, dest=dest, config=config, data_root=args.data_root, display_name=args.display_name,
                       paradigm=args.paradigm, device=args.device, run_dir=args.run_dir, force=args.force)
    print(json.dumps(written, indent=2))
    hint = "from the repository root; pick an idle GPU" if args.device.startswith("cuda") else "from the repository root"
    print(f"Next ({hint}): python scripts/check_method.py "
          f"--config {_repo_path(Path(written['config']))} --device {args.device}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
