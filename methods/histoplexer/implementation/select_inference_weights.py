#!/usr/bin/env python3
"""Select the HistoPlexer generator weights used for inference.

The benchmark uses one final training checkpoint per cohort. Three weight sets
derived from it are compared on the validation split only:

* ``ema``: the exponential-moving-average generator (``trans_ema_state_dict``);
* ``rawG``: the generator without averaging (``trans_state_dict``);
* ``ema_bnreest``: the EMA generator after re-estimating the BatchNorm running
  statistics on ``--bn-patches`` randomly chosen training patches (seed 0,
  cumulative average, batches of 8).

The selection criterion is the validation slide-macro pixel PCC: for each slide,
the pixels of all its validation patches are pooled per marker and correlated
with the reference; markers are averaged within a slide (finite values only),
then slides are averaged. Predictions are quantized to 8 bits exactly as
``sp_infer.py`` writes them. The selected weights are saved as
``trans_ema_state_dict`` of a new checkpoint so that ``sp_infer.py`` can run
test inference unchanged.

Usage::

    python select_inference_weights.py \
        --infer-config native_infer_config.json \
        --train-csv train.csv \
        --output-dir runs/histoplexer/selection
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

import sp_infer as spi
from src.models.generator import unet_translator


def _strip(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return {k[7:] if k.startswith("module.") else k: v for k, v in state_dict.items()}


def _build(state_dict: Dict[str, torch.Tensor], cfg: Dict[str, Any], output_nc: int, device: torch.device):
    model = unet_translator(
        input_nc=int(cfg.get("input_nc", 3)),
        output_nc=output_nc,
        use_high_res=bool(cfg.get("use_high_res", True)),
        use_multiscale=bool(cfg.get("use_multiscale", True)),
        ngf=int(cfg.get("ngf", 32)),
        depth=int(cfg.get("depth", 6)),
        encoder_padding=int(cfg.get("encoder_padding", 1)),
        decoder_padding=int(cfg.get("decoder_padding", 1)),
        device=device,
        extra_feature_size=int(cfg.get("fm_feature_size", 0)),
    )
    model.load_state_dict(state_dict, strict=True)
    return model.to(device).eval()


class _ValidationPatches(torch.utils.data.Dataset):
    def __init__(self, records, slide_index, root_dir, target_root, input_size, input_nc, patch_size, n_channels, channels):
        self.records = records
        self.slide_index = slide_index
        self.he = spi.HEPatchDataset(records, root_dir, input_size, input_nc)
        self.target_root = target_root
        self.patch_size = patch_size
        self.n_channels = n_channels
        self.channels = channels

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        image = self.he[index]["image"]
        path = spi._to_abs(self.target_root, self.records[index].target_path_rel)
        target = np.asarray(np.load(path, mmap_mode="r"), dtype=np.float32)
        if self.channels:
            target = target[:, :, self.channels]
        if target.shape != (self.patch_size, self.patch_size, self.n_channels):
            raise ValueError(f"Unexpected target shape {target.shape} for {path}")
        return image, torch.from_numpy(np.clip(target, 0, 255) / 255.0), self.slide_index[index]


def _reestimate_batchnorm(model, dataset, n_patches: int, device: torch.device) -> None:
    for module in model.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            module.reset_running_stats()
            module.momentum = None  # cumulative moving average over all batches
            module.train()
    with torch.no_grad():
        for start in range(0, n_patches, 8):
            batch = torch.stack([dataset[j]["image"] for j in range(start, min(start + 8, n_patches))])
            model(batch.to(device), None)
    model.eval()


def select(args: argparse.Namespace) -> Dict[str, Any]:
    infer_cfg = json.loads(Path(args.infer_config).read_text())
    checkpoint_path = Path(args.checkpoint or infer_cfg["checkpoint_path"])
    ckpt_cfg = json.loads((checkpoint_path.parent / "config.json").read_text())
    output_nc = int(ckpt_cfg.get("output_nc", infer_cfg.get("output_nc", 11)))
    patch_size = int(infer_cfg.get("patch_size", ckpt_cfg.get("patch_size", 256)))
    use_high_res = bool(ckpt_cfg.get("use_high_res", True))
    if use_high_res:
        input_size = int(infer_cfg.get("he_patch_size", patch_size * int(infer_cfg.get("he_patch_scale", 4))))
    else:
        input_size = int(infer_cfg.get("he_patch_size", patch_size))
    input_nc = int(ckpt_cfg.get("input_nc", 3))
    columns = infer_cfg.get("csv_columns") or {}
    image_col = columns.get("image_path", "image_path")
    root_dir = infer_cfg["root_dir"]
    target_root = args.target_root or root_dir
    device = torch.device(args.device)

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    train_rows = list(csv.DictReader(open(args.train_csv, newline="")))
    rng = np.random.RandomState(args.bn_seed)
    n_bn = min(args.bn_patches, len(train_rows))
    bn_rows = [train_rows[i] for i in rng.choice(len(train_rows), n_bn, replace=False)]
    bn_records = [spi.PatchRecord("", 0, 0, row[image_col], "") for row in bn_rows]
    bn_dataset = spi.HEPatchDataset(bn_records, root_dir, input_size, input_nc)
    model_bn = _build(_strip(checkpoint["trans_ema_state_dict"]), ckpt_cfg, output_nc, device)
    _reestimate_batchnorm(model_bn, bn_dataset, n_bn, device)

    state_dicts = {
        "ema": _strip(checkpoint["trans_ema_state_dict"]),
        "rawG": _strip(checkpoint["trans_state_dict"]),
        "ema_bnreest": {k: v.detach().cpu() for k, v in model_bn.state_dict().items()},
    }
    models = {
        "ema": _build(state_dicts["ema"], ckpt_cfg, output_nc, device),
        "rawG": _build(state_dicts["rawG"], ckpt_cfg, output_nc, device),
        "ema_bnreest": model_bn,
    }

    valid_csv = args.valid_csv or str(infer_cfg["csv_path"]).replace("{split}", "valid")
    slides = spi._group_records_by_slide(dict(infer_cfg), valid_csv)
    names = sorted(slides)
    records: List[Any] = []
    slide_index: List[int] = []
    for k, name in enumerate(names):
        records += slides[name]
        slide_index += [k] * len(slides[name])
    dataset = _ValidationPatches(
        records, slide_index, root_dir, target_root, input_size, input_nc, patch_size, output_nc,
        ckpt_cfg.get("channels"),
    )
    loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, num_workers=args.num_workers, shuffle=False)

    # Per slide and marker: n, sum p, sum g, sum p^2, sum g^2, sum p*g.
    acc = {v: torch.zeros(len(names), 6, output_nc, dtype=torch.float64, device=device) for v in models}
    with torch.no_grad():
        for x, g, si in loader:
            x, g, si = x.to(device), g.to(device).double(), si.to(device)
            for variant, model in models.items():
                p = model(x, None)[-1]
                p = spi._center_crop_tensor(p, patch_size).clamp(0, 1).mul(255).round().div(255)
                p = p.permute(0, 2, 3, 1).double()
                stats = torch.stack(
                    [
                        torch.full_like(p.sum((1, 2)), p.shape[1] * p.shape[2]),
                        p.sum((1, 2)), g.sum((1, 2)), (p * p).sum((1, 2)), (g * g).sum((1, 2)), (p * g).sum((1, 2)),
                    ],
                    1,
                )
                acc[variant].index_add_(0, si, stats)

    results: Dict[str, Any] = {}
    for variant in models:
        a = acc[variant].cpu().numpy()
        n = a[:, 0]
        cov = a[:, 5] / n - a[:, 1] * a[:, 2] / n**2
        var_p = a[:, 3] / n - (a[:, 1] / n) ** 2
        var_g = a[:, 4] / n - (a[:, 2] / n) ** 2
        with np.errstate(all="ignore"):
            pcc = cov / np.sqrt(var_p * var_g)
            pcc = np.where(np.isfinite(pcc), pcc, np.nan)
            per_slide = np.nanmean(pcc, 1)
        finite = np.isfinite(per_slide)
        results[variant] = {
            "slide_macro_pixel_pcc": float(np.nanmean(per_slide)) if finite.any() else None,
            "n_slides": len(names),
            "n_finite_slides": int(finite.sum()),
        }

    def score(variant: str) -> float:
        value = results[variant]["slide_macro_pixel_pcc"]
        return -np.inf if value is None else value

    best = max(models, key=score)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "rule": "max validation slide-macro pixel PCC over {ema, rawG, ema_bnreest}",
        "results": results,
        "selected": best,
        "checkpoint": str(checkpoint_path),
        "valid_csv": valid_csv,
        "n_valid_patches": len(records),
        "bn_train_patches": n_bn,
        "bn_seed": args.bn_seed,
    }
    (out_dir / "selection_valid.json").write_text(json.dumps(summary, indent=2))
    ckpt_dir = out_dir / "ckpt"
    ckpt_dir.mkdir(exist_ok=True)
    shutil.copy2(checkpoint_path.parent / "config.json", ckpt_dir / "config.json")
    torch.save(
        {"trans_ema_state_dict": state_dicts[best], "derived_from": str(checkpoint_path), "variant": best},
        ckpt_dir / "checkpoint.pt",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--infer-config", required=True, help="sp_infer.py JSON config")
    parser.add_argument("--train-csv", required=True, help="Training patch CSV (BatchNorm re-estimation)")
    parser.add_argument("--valid-csv", default=None, help="Validation patch CSV; default: csv_path with {split}=valid")
    parser.add_argument("--checkpoint", default=None, help="Final training checkpoint; default: checkpoint_path")
    parser.add_argument("--target-root", default=None, help="Root of target arrays; default: root_dir")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--bn-patches", type=int, default=512)
    parser.add_argument("--bn-seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    print(json.dumps(select(parser.parse_args()), indent=2))


if __name__ == "__main__":
    main()
