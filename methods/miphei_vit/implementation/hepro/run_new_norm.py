"""
Entrypoint script to run trainings (src.new_norm_train.train_patchgan).

Examples:
  python run_new_norm.py +default_configs=miphei-vit data=crc-codex-inv-red-filter paths.data_root=/path/to/data
  python run_new_norm.py +default_configs=gigatime data=crc-codex-inv-red-filter paths.data_root=/path/to/data
  python run_new_norm.py +archs=dpt model=uni data=crc-codex-inv-red-filter paths.data_root=/path/to/data
"""

from datetime import datetime
import os
from pathlib import Path
import shutil
import yaml
import hydra
from omegaconf import DictConfig
import wandb

from src.new_norm_train import train_patchgan

@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg: DictConfig) -> None:
    """
    Main function for training the model.

    This function parses command-line arguments, loads the configuration file,
    and calls the appropriate training function based on the specified mode.

    Args:
        None

    Returns:
        None
    """
    # Parse command-line arguments

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")
    # Run directories go to <output.run_dir>/logs-new-norm when the config sets
    # output.run_dir, otherwise to ./logs-new-norm.
    log_root = Path(cfg.output.run_dir) / "logs-new-norm" if cfg.get("output") and cfg.output.get("run_dir") else Path("logs-new-norm")
    log_root.mkdir(parents=True, exist_ok=True)
    logdir = log_root / "fm_{}_{}_frozen_{}_lora_{}_{}_{}".format(
         cfg.model.model_name, cfg.model.encoder.encoder_name, cfg.model.encoder.frozen, cfg.model.use_lora, cfg.data.cohort, timestamp)
    logdir.mkdir()
    #  TODO: check validity of config
    with open(str(logdir / "status.txt"), "w") as f:
        f.write("not finished")
    #shutil.copy(args.config_path, str(logdir / "config.yaml"))
    write_github_logs(logdir)
    train_patchgan(cfg, str(logdir))

    # Publish the two files read by sp_infer.py (config.yaml, model.weights.ckpt)
    # to output.checkpoint_dir when it is set.
    checkpoint_dir = cfg.output.get("checkpoint_dir") if cfg.get("output") else None
    if checkpoint_dir:
        checkpoint_dir = Path(checkpoint_dir)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(logdir / "config.yaml", checkpoint_dir / "config.yaml")
        shutil.copy2(logdir / "model.weights.ckpt", checkpoint_dir / "model.weights.ckpt")
        with open(checkpoint_dir / "source_run.txt", "w", encoding="utf-8") as handle:
            handle.write(str(logdir.resolve()) + "\n")

    with open(str(logdir / "status.txt"), "w") as f:
            f.write("finished")
    wandb.finish()


def load_config(config_path: str) -> dict:
    """
    Load a YAML configuration file.

    Args:
        config_path (str): The path to the configuration file.

    Returns:
        dict: The loaded configuration.

    """
    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)
    return config


def write_github_logs(logdir):
    github_file = str(logdir / "github_log.txt")
    os.system(f"git rev-parse --short HEAD >>{github_file}")
    os.system(f"git diff HEAD >>{github_file}")


if __name__ == '__main__':
    main()
