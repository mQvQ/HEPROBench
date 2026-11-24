from __future__ import annotations

import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from methods.runner_utils import (
    cli_args,
    emit_or_run,
    gpu_index,
    inference_payload,
    load_config,
    native_task,
    object_at,
    parser,
    python_command,
    resolve_known_paths,
    resolve_path,
    run_dir,
    set_default,
    set_from,
    split_csv,
    training_command,
    write_json,
)


HERE = Path(__file__).resolve().parent
IMPLEMENTATION = HERE / "implementation"


def main() -> int:
    args = parser("HEPROBench adapter for the HEX pipeline").parse_args()
    config, source = load_config(args.config)
    destination = run_dir(config, args.task)

    if args.task == "train":
        task_cfg = native_task(config, "train")
        values = task_cfg.get("args", {})
        if not isinstance(values, dict):
            raise ValueError("native.train.args must be an object")
        values = dict(values)
        data, train, output = object_at(config, "data"), object_at(config, "train"), object_at(config, "output")
        set_from(values, "dataroot", data.get("root_dir"))
        set_from(values, "train_csv", split_csv(data, "train"))
        set_from(values, "val_csv", split_csv(data, "valid"))
        set_from(values, "save_dir", output.get("checkpoint_dir"), str(destination))
        set_from(values, "batch_size_per_gpu", train.get("batch_size"))
        for key in (
            "epochs",
            "stage1_epochs",
            "eval_every_epochs",
            "ckpt_every_epochs",
            "limit_train_batches",
            "lr",
            "lr_gamma",
            "num_workers",
            "img_size",
            "musk_img_size",
            "seed",
        ):
            set_from(values, key, train.get(key), data.get(key))
        set_from(values, "device", object_at(config, "runtime").get("device"))
        launcher = task_cfg.get("launcher", {})
        if isinstance(launcher, dict) and str(launcher.get("type", "python")).lower() == "torchrun":
            values["distributed"] = True
        values = resolve_known_paths(values, source)
        label_cache = task_cfg.get("label_cache_dir")
        if label_cache:
            # Precomputed targets from cache_labels.py (same values as on-the-fly).
            os.environ["HEX_LABEL_CACHE"] = str(resolve_path(label_cache, source))
        command = training_command(
            IMPLEMENTATION / "run.py",
            cli_args(values, task_cfg.get("extra_args", [])),
            config,
            task_cfg,
        )
        return emit_or_run(command, cwd=IMPLEMENTATION, dry_run=args.dry_run)

    payload, _ = inference_payload(config, source, method_name="HEX")
    set_default(payload, "out_root", str(destination / "predictions"))
    set_default(payload, "gpu_id", gpu_index(object_at(config, "runtime").get("device")))
    native_path = write_json(payload, destination / "native_infer_config.json")
    command = python_command(IMPLEMENTATION / "infer_eval" / "infer_official.py", ["--config", str(native_path)], config)
    return emit_or_run(command, cwd=IMPLEMENTATION, dry_run=args.dry_run, native_config=native_path)


if __name__ == "__main__":
    raise SystemExit(main())
