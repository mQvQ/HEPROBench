"""HEX frozen-encoder continuation with validation selection (SMU-CRC panels).

Used for the SMU-CRC-P1/P2 cohorts, where the 120-epoch protocol exceeds the
training budget. Phase 1 is the standard training for 10 epochs
(``run.py ... --epochs 10 --stage1_epochs 100``; the checkpoint at the end of
epoch 10 is ``checkpoint_step_<10 * steps_per_epoch>.pth``). Phase 2 is this
script: a weights-only warm start from that checkpoint (optimizer, GradScaler
and adaptive loss re-initialized; learning rate resumed at lr * lr_gamma**10;
FDS epoch counters set to 10), heads only with the visual encoder in eval mode,
validation after every epoch, at least 5 and at most 10 frozen epochs, early
stop after 3 epochs without a relative improvement of 0.1 % in validation MSE,
and selection of the lowest validation MSE (the warm-start checkpoint is a
candidate). The selected weights are written to ``checkpoints/best_validation.pth``
and ``checkpoints/checkpoint_step_<selected>.pth``.

Usage:
  HEX_LABEL_CACHE=/path/to/labels/<cohort> python budget_train.py \
    --dataroot /path/to/cohort --panel_key panel-1 --save_dir /path/to/run \
    --epochs 20 --stage1_epochs 10 --budget_start_epoch 10 \
    --pretrained_ckpt /path/to/run/checkpoints/checkpoint_step_<10 epochs>.pth \
    --batch_size_per_gpu 16 --num_workers 2 --label_scale 255 --log_interval 100
"""

from __future__ import annotations

import argparse
import json
import os
import time
from contextlib import nullcontext
from os.path import join
from typing import Tuple

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torchvision import transforms

import robust_loss_pytorch

from hex.official_utils import CustomModel as CustomModelFDS
from hex.official_protocol import init_moments, accumulate_moments, finish_epoch, use_fds
from hex.utils import CustomDataset, print_network, seed_torch


def setup_distributed() -> None:
    dist.init_process_group("nccl")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))


def cleanup() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--dataroot", type=str, required=True, help="Root containing *_patch_meta.csv and images/targets")
    p.add_argument("--save_dir", type=str, required=True, help="Output directory for runs/ and checkpoints/")
    p.add_argument("--budget_start_epoch", type=int, default=10)
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--stage1_epochs", type=int, default=100)
    p.add_argument("--max_iters", type=int, default=100_000)
    p.add_argument("--eval_interval", type=int, default=10_000)
    p.add_argument("--ckpt_interval", type=int, default=10_000)
    p.add_argument("--stage1_iters", type=int, default=83_333, help="Train last 4 encoder layers + heads")
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--lr_gamma", type=float, default=0.95, help="Exponential decay factor per epoch")
    p.add_argument("--batch_size_per_gpu", type=int, default=16, help="Benchmark setting (per-process batch size)")
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--img_size", type=int, default=384)
    p.add_argument("--musk_img_size", type=int, default=384, help="Must match MUSK config, e.g. 256 or 384")
    p.add_argument("--pretrained_ckpt", type=str, default="", help="Optional checkpoint to load (state_dict)")
    p.add_argument("--panel_key", type=str, default="default")
    p.add_argument("--norm", choices=["paper", "imagenet"], default="imagenet")
    p.add_argument("--log_interval", type=int, default=100)
    p.add_argument("--log_file", type=str, default="", help="Default: <save_dir>/train.log")

    p.add_argument("--label_scale", type=float, default=255.0, help="Divide targets by this value (default: 255 -> [0,1])")

    p.add_argument("--distributed", action="store_true", help="Enable DDP (torchrun). Default is single-GPU.")
    return p.parse_args()


def _set_trainable(model: CustomModelFDS, *, stage: str) -> None:
    for p in model.parameters():
        p.requires_grad = False

    if stage == "stage1":
        for layer in model.visual.beit3.encoder.layers[-4:]:
            for p in layer.parameters():
                p.requires_grad = True
        for p in model.visual.beit3.encoder.layer_norm.parameters():
            p.requires_grad = True
    elif stage == "stage2":
        pass
    else:
        raise ValueError(f"unknown stage: {stage}")

    for p in model.regression_head.parameters():
        p.requires_grad = True
    for p in model.regression_head1.parameters():
        p.requires_grad = True


def _all_reduce_moments(moments: Tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    count, sum1, sum2 = moments
    dist.all_reduce(count, op=dist.ReduceOp.SUM)
    dist.all_reduce(sum1, op=dist.ReduceOp.SUM)
    dist.all_reduce(sum2, op=dist.ReduceOp.SUM)
    return count, sum1, sum2


def main() -> None:
    args = parse_args()
    if args.distributed:
        setup_distributed()
        local_rank = int(os.environ["LOCAL_RANK"])
        global_rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        device = torch.device(f"cuda:{local_rank}")
        seed_torch(global_rank)
    else:
        local_rank = 0
        global_rank = 0
        world_size = 1
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        seed_torch(0)

    if args.label_scale <= 0:
        raise ValueError("--label_scale must be > 0")

    save_dir = args.save_dir
    dataroot = args.dataroot
    os.makedirs(save_dir, exist_ok=True)
    checkpoint_dir = join(save_dir, "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)

    log_path = args.log_file or join(save_dir, "train.log")
    log_f = open(log_path, "a", encoding="utf-8") if global_rank == 0 else None

    def _log(message: str) -> None:
        if global_rank != 0:
            return
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{ts}] {message}"
        print(line, flush=True)
        if log_f is not None:
            log_f.write(line + "\n")
            log_f.flush()

    _log("Starting HEX training (targets normalized to [0,1])")
    _log("Args: " + json.dumps(vars(args), sort_keys=True))

    if args.norm == "paper":
        normalize = transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
    else:
        from timm.data.constants import IMAGENET_INCEPTION_MEAN, IMAGENET_INCEPTION_STD

        normalize = transforms.Normalize(mean=IMAGENET_INCEPTION_MEAN, std=IMAGENET_INCEPTION_STD)

    transform_train = transforms.Compose(
        [
            transforms.CenterCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(90),
            transforms.Resize((args.img_size, args.img_size)),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.01),
            transforms.ToTensor(),
            normalize,
        ]
    )
    transform_val = transforms.Compose(
        [
            transforms.CenterCrop(224),
            transforms.Resize((args.img_size, args.img_size)),
            transforms.ToTensor(),
            normalize,
        ]
    )

    train_dataset = CustomDataset(dataroot=dataroot, phase="train", panel_key=args.panel_key, transform=transform_train)
    val_dataset = CustomDataset(dataroot=dataroot, phase="valid", panel_key=args.panel_key, transform=transform_val)
    num_outputs = int(np.asarray(train_dataset[0][1]).shape[0])

    if args.distributed:
        train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=global_rank, shuffle=True)
        val_sampler = DistributedSampler(val_dataset, num_replicas=world_size, rank=global_rank, shuffle=False)
        train_shuffle = False
        val_shuffle = False
    else:
        train_sampler = None
        val_sampler = None
        train_shuffle = True
        val_shuffle = False

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size_per_gpu,
        sampler=train_sampler,
        shuffle=train_shuffle,
        num_workers=args.num_workers,
        drop_last=True,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size_per_gpu,
        sampler=val_sampler,
        shuffle=val_shuffle,
        num_workers=args.num_workers,
        drop_last=False,
        pin_memory=True,
    )

    if len(train_loader) == 0:
        raise RuntimeError("Empty training loader")
    args.max_iters = args.epochs * len(train_loader)
    args.stage1_iters = args.stage1_epochs * len(train_loader)
    args.eval_interval = len(train_loader)
    args.ckpt_interval = len(train_loader)
    _log("Effective epoch protocol: " + json.dumps(vars(args), sort_keys=True))
    with open(join(save_dir, "effective_args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    assert args.musk_img_size == 384
    model = CustomModelFDS(visual_output_dim=1024, num_outputs=num_outputs,
                           fds_active_markers=list(range(num_outputs))).to(device)
    _log("OFFICIAL_FDS commit=f5224d53f5922aac0b7f4c9d8a83802e9c93cfa9 bins=50 per_marker=True stats_epochs=0..49 smoothing_epochs=10..49")

    if args.pretrained_ckpt:
        state_dict = torch.load(args.pretrained_ckpt, map_location="cpu")
        model.load_state_dict(state_dict, strict=True)

    if args.distributed:
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=True)

    model_for_cfg = model.module if args.distributed else model
    _set_trainable(model_for_cfg, stage="stage1")

    if global_rank == 0:
        print_network(model)
        _log("Stage: stage1 (last 4 encoder layers + heads trainable)")

    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr * args.lr_gamma ** args.budget_start_epoch)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=args.lr_gamma)

    criterion_ad = robust_loss_pytorch.adaptive.AdaptiveLossFunction(num_dims=num_outputs, float_dtype=torch.float32, device=local_rank)
    optimizer.add_param_group({"params": criterion_ad.parameters(), "lr": args.lr * args.lr_gamma ** args.budget_start_epoch, "name": "criterion_ad"})

    try:
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    except Exception:
        scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))

    if len(train_loader) == 0 or len(val_loader) == 0:
        raise RuntimeError("Empty train/validation loader")
    checked_fds_stages = set()
    assert args.pretrained_ckpt and args.budget_start_epoch == 10 and args.stage1_epochs == 10
    assert not args.distributed, "Budget continuation currently single GPU only"
    global_step = args.budget_start_epoch * len(train_loader)
    epoch = args.budget_start_epoch
    best_mse = float("inf")
    reference_mse = float("inf")
    stale = 0
    best_step = None
    budget_stop = False
    _log("BUDGET_CONTINUATION: weights-only warm start; optimizer/scaler/adaptive loss reset; FDS buffers restored before last epoch statistics update; epoch counter synchronized")
    for fds in model_for_cfg.FDS:
        fds.epoch.fill_(args.budget_start_epoch)
    # Evaluate the warm-start checkpoint on the same fixed validation set.
    model.eval()
    model_for_cfg.training_status = False
    baseline_sse = 0.0
    baseline_n = 0
    with torch.inference_mode():
        for x, y, *_ in val_loader:
            x = x.to(device, dtype=torch.float16)
            y = y.to(device, dtype=torch.float32) / args.label_scale
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                z, _ = model(x, y, epoch)
            baseline_sse += float(((z.float()-y)**2).sum().item())
            baseline_n += y.numel()
    best_mse = reference_mse = baseline_sse / baseline_n
    assert np.isfinite(best_mse)
    best_step = global_step
    import shutil
    shutil.copyfile(args.pretrained_ckpt, join(checkpoint_dir, "best_validation.pth"))
    with open(join(save_dir, "budget_validation.jsonl"), "a") as f:
        f.write(json.dumps(dict(epoch=epoch, step=global_step, mse=best_mse, baseline=True))+"\n")
    while global_step < args.max_iters and not budget_stop:
        if args.distributed and train_sampler is not None:
            train_sampler.set_epoch(epoch)

        if global_step >= args.stage1_iters:
            _set_trainable(model_for_cfg, stage="stage2")
            if global_rank == 0:
                _log(f"Stage switch: stage2 at step={global_step} epoch={epoch} (heads only trainable)")
        else:
            _set_trainable(model_for_cfg, stage="stage1")

        model.train()
        if epoch >= args.stage1_epochs:
            model_for_cfg.visual.eval()
        model_for_cfg.training_status = use_fds(epoch)

        moments = init_moments(model_for_cfg, device) if use_fds(epoch) else None
        running_loss = 0.0
        step_in_epoch = 0

        for inputs, labels, *_ in train_loader:
            if global_step >= args.max_iters:
                break

            inputs = inputs.to(device, non_blocking=True, dtype=torch.float16)
            labels = labels.to(device, non_blocking=True, dtype=torch.float32)
            if args.label_scale != 1.0:
                labels = labels / float(args.label_scale)

            optimizer.zero_grad(set_to_none=True)
            autocast_ctx = torch.autocast(device_type="cuda", dtype=torch.float16) if device.type == "cuda" else nullcontext()
            with autocast_ctx:
                outputs, raw_features = model(inputs, labels, epoch)
                loss = torch.mean(criterion_ad.lossfun(outputs.to(dtype=torch.float32) - labels.to(dtype=torch.float32)))

            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at step {global_step}")
            scaler.scale(loss).backward()
            fds_active = use_fds(epoch) and epoch >= 10
            stage_key = "stage1" if any(p.requires_grad for p in model_for_cfg.visual.parameters()) else "stage2"
            if fds_active and stage_key not in checked_fds_stages:
                heads = list(model_for_cfg.regression_head.parameters())
                assert all(p.grad is not None for p in heads), "FDS disconnected regression head"
                assert any(bool((p.grad != 0).any()) for p in heads), "FDS head gradients all zero"
                if stage_key == "stage1":
                    vp = [p for p in model_for_cfg.visual.parameters() if p.requires_grad]
                    assert any(p.grad is not None and bool((p.grad != 0).any()) for p in vp), "FDS disconnected encoder"
                checked_fds_stages.add(stage_key)
                _log(f"FDS_GRADIENT_PASS stage={stage_key} step={global_step} epoch={epoch}")
            scaler.step(optimizer)
            scaler.update()

            running_loss += float(loss.item())
            step_in_epoch += 1
            global_step += 1

            if moments is not None:
                accumulate_moments(moments, raw_features, labels)

            if global_step <= 3 or global_step % args.log_interval == 0:
                lr0 = optimizer.param_groups[0]["lr"]
                _log(f"step={global_step} epoch={epoch} loss={float(loss.item()):.6f} lr={lr0:.2e} peak_gpu_mib={torch.cuda.max_memory_allocated()/2**20:.0f}")

            if global_step % args.eval_interval == 0:
                model.eval()
                model_for_cfg.training_status = False

                all_labels = []
                all_preds = []
                autocast_eval_ctx = torch.autocast(device_type="cuda", dtype=torch.float16) if device.type == "cuda" else nullcontext()
                with torch.no_grad(), autocast_eval_ctx:
                    for v_inputs, v_labels, *_ in val_loader:
                        v_inputs = v_inputs.to(device, non_blocking=True, dtype=torch.float16)
                        v_labels = v_labels.to(device, non_blocking=True, dtype=torch.float32)
                        if args.label_scale != 1.0:
                            v_labels = v_labels / float(args.label_scale)
                        v_outputs, _ = model(v_inputs, v_labels, epoch)
                        all_labels.append(v_labels.to(dtype=torch.float32))
                        all_preds.append(v_outputs.to(dtype=torch.float32))

                all_labels_t = torch.cat(all_labels, dim=0)
                all_preds_t = torch.cat(all_preds, dim=0)

                if args.distributed:
                    gathered_labels = [torch.zeros_like(all_labels_t) for _ in range(world_size)]
                    gathered_preds = [torch.zeros_like(all_preds_t) for _ in range(world_size)]
                    dist.all_gather(gathered_labels, all_labels_t)
                    dist.all_gather(gathered_preds, all_preds_t)
                    if global_rank == 0:
                        labels_np = torch.cat(gathered_labels).cpu().numpy()
                        preds_np = torch.cat(gathered_preds).cpu().numpy()
                        mse_per_marker = np.nanmean((labels_np - preds_np) ** 2, axis=0)
                        overall_mse = float(np.nanmean(mse_per_marker))
                        _log(f"eval step={global_step} epoch={epoch} mse_val_avg={overall_mse:.6f}")
                else:
                    labels_np = all_labels_t.cpu().numpy()
                    preds_np = all_preds_t.cpu().numpy()
                    mse_per_marker = np.nanmean((labels_np - preds_np) ** 2, axis=0)
                    overall_mse = float(np.nanmean(mse_per_marker))
                    _log(f"eval step={global_step} epoch={epoch} mse_val_avg={overall_mse:.6f}")

                a = labels_np - labels_np.mean(axis=0, keepdims=True)
                b = preds_np - preds_np.mean(axis=0, keepdims=True)
                denom = np.sqrt((a*a).sum(axis=0) * (b*b).sum(axis=0))
                pcc = np.divide((a*b).sum(axis=0), denom, out=np.full_like(denom, np.nan), where=denom>0)
                if not np.isfinite(overall_mse):
                    raise FloatingPointError("Nonfinite validation MSE")
                meaningful = overall_mse < reference_mse * 0.999
                if meaningful:
                    reference_mse = overall_mse
                    stale = 0
                else:
                    stale += 1
                if overall_mse < best_mse:
                    best_mse = overall_mse
                    best_step = global_step
                    best_path = join(checkpoint_dir, "best_validation.pth")
                    state = model_for_cfg.state_dict()
                    if not all(bool(torch.isfinite(v).all()) for v in state.values() if v.is_floating_point()):
                        raise FloatingPointError("Nonfinite best checkpoint")
                    torch.save(state, best_path + ".tmp")
                    os.replace(best_path + ".tmp", best_path)
                completed_frozen_epochs = epoch + 1 - args.budget_start_epoch
                budget_stop = completed_frozen_epochs >= 5 and stale >= 3
                record = dict(epoch=epoch+1, step=global_step, mse=overall_mse,
                    pcc_per_marker=pcc.tolist(), pcc_mean=float(np.nanmean(pcc)),
                    best_mse=best_mse, best_step=best_step, stale=stale,
                    completed_frozen_epochs=completed_frozen_epochs, stop=budget_stop)
                with open(join(save_dir, "budget_validation.jsonl"), "a") as f:
                    f.write(json.dumps(record)+"\n")
                _log("BUDGET_VALIDATION " + json.dumps(record))
                model.train()
                if epoch >= args.stage1_epochs:
                    model_for_cfg.visual.eval()
                model_for_cfg.training_status = use_fds(epoch)

            if global_rank == 0 and global_step % args.ckpt_interval == 0:
                state = model.module.state_dict() if args.distributed else model.state_dict()
                ckpt_path = join(checkpoint_dir, f"checkpoint_step_{global_step}.pth")
                if not all(bool(torch.isfinite(v).all()) for v in state.values() if v.is_floating_point()):
                    raise FloatingPointError("Nonfinite checkpoint parameters")
                torch.save(state, ckpt_path + ".tmp")
                os.replace(ckpt_path + ".tmp", ckpt_path)
                _log(f"saved checkpoint: {ckpt_path}")

        avg_loss = torch.tensor(running_loss / max(1, step_in_epoch), device=device, dtype=torch.float32)
        if args.distributed:
            dist.all_reduce(avg_loss, op=dist.ReduceOp.SUM)
            avg_loss = avg_loss / world_size
        _log(f"epoch_end epoch={epoch} step={global_step} loss_avg={float(avg_loss.item()):.6f}")

        if moments is not None:
            if args.distributed:
                moments = _all_reduce_moments(moments)
            finish_epoch(model_for_cfg, moments, epoch)
            _log(f"official_fds_update epoch={epoch} next_epoch={epoch+1}")

        scheduler.step()
        if args.distributed:
            dist.barrier()
        epoch += 1

    assert best_step is not None
    # Downstream existing evaluators resolve max_iters -> checkpoint_step_N.pth.
    # Point them to the selected validation checkpoint, not the last epoch.
    import shutil
    selected = join(checkpoint_dir, f"checkpoint_step_{best_step}.pth")
    shutil.copyfile(join(checkpoint_dir, "best_validation.pth"), selected + ".selected.tmp")
    os.replace(selected + ".selected.tmp", selected)
    args.max_iters = best_step
    with open(join(save_dir, "effective_args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)
    with open(join(save_dir, "budget_complete.json"), "w") as f:
        json.dump(dict(stopped_epoch=epoch, stopped_step=global_step, selected_step=best_step,
            best_validation_mse=best_mse, checkpoint=selected,
            protocol="10 epochs fine-tune + 5..10 epochs frozen, validation MSE selection",
            optimizer_reset_at_transition=True), f, indent=2)
    _log("TRAINING_COMPLETE")
    if log_f is not None:
        log_f.close()
    cleanup()


if __name__ == "__main__":
    main()

