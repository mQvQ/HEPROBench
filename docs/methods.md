# Methods

Each benchmarked method keeps its own implementation under
`methods/<name>/implementation/` (upstream revisions in
[UPSTREAM.md](../UPSTREAM.md)). A thin runner (`methods/<name>/runner.py`)
translates the shared experiment JSON into the method's native command; the
shared CLI does not replace a method's model, losses or training loop. The
registry is [`methods/registry.json`](../methods/registry.json), the experiment
configurations used for the benchmark are in
[`configs/experiments/`](../configs/experiments).

All methods receive the same 256 × 256-pixel H&E patches and the same splits
and normalized targets. The settings below are those of the CRC-CODEX runs;
dataset-specific values (channel counts, paths) come from the dataset
configuration.

## Paired generation

### Pix2Pix (`pix2pix`)

**Implementation.** `methods/pytorch_cyclegan_and_pix2pix/implementation/train.py`
(training), `sp_infer.py` (inference). U-Net-256 generator with batch
normalization and dropout, 3-layer PatchGAN discriminator, vanilla GAN loss and
L1 loss with weight 100. The H&E image is tiled across the target channel count
as input (`HE2SPREPEAT` dataset). Adam, learning rate 2 × 10⁻⁴, β₁ 0.5, batch
16, 100,000 iterations at constant learning rate, last checkpoint. No
augmentation. Inference runs the generator in evaluation mode.

### HistoPlexer (`histoplexer`)

**Implementation.** `methods/histoplexer/implementation/bin/train_imc01.py`
(training), `sp_infer.py` (inference), `select_inference_weights.py` (choice of
inference weights). HistoPlexer was developed for H&E and IMC images of serial
sections. Besides an adversarial loss it uses a Gaussian pyramid loss (weight
5) and a patch-wise contrastive (ASP) loss (weight 1) on features of a frozen
VGG19 encoder, designed to tolerate the displacement between sections; R1
regularization of the discriminator. The generator, the Gaussian pyramid loss
and the adversarial losses are those of the upstream implementation; the
generator keeps its final ReLU.

**Correction of the contrastive loss.** In the upstream implementation, the
VGG features of the generated image used by the patch-wise contrastive loss are
computed inside `torch.no_grad()`, and the per-channel losses are combined with
`torch.tensor(...)`; the contrastive loss therefore passes no gradient to the
generator. In this repository the features of the generated image keep the
autograd graph (the VGG weights stay frozen, and only the reference features
are computed without gradients), the per-channel losses are combined with
`torch.stack`, and the gradients of the feature-sampling network are reset at
every step (`src/trainers/histoplexer_trainer.py`, `_get_asp_loss` and the
generator update). Checkpoints store the feature-sampling network so that
training resumes with its state.

Settings: same input and output size (256 → 256; the upstream code supports
equal sizes), learning rates 2 × 10⁻³ (generator and feature sampler) and
1.25 × 10⁻⁴ (discriminator), probabilistic generator updates, seed 96, 100,000
outer iterations (the generator is updated in about two thirds of them), batch
1–2 depending on the number of markers (HEMIT: batch 8), checkpoints every
10,000 iterations. Inference uses the final checkpoint; among the EMA
generator, the raw generator and the EMA generator with BatchNorm statistics
re-estimated on 512 training patches, the one with the highest validation
slide-macro pixel PCC is used (`select_inference_weights.py`).

## Unpaired generation

### CycleGAN (`cyclegan`)

**Implementation.** `methods/pytorch_cyclegan_and_pix2pix/implementation/train.py`
with `--model cycle_gan`. ResNet-9-block generators with instance
normalization, PatchGAN discriminators, LSGAN loss, cycle-consistency weights
10/10, no identity loss, image pool 50. Paired patches are used as two
unpaired domains (`HE2SP` dataset, 3-channel input). Adam 2 × 10⁻⁴, β₁ 0.5,
batch 16, 100,000 iterations at constant learning rate, last checkpoint. Where
training produced non-finite weights, the checkpoint is chosen among the saved
ones by validation slide-macro pixel PCC
(`implementation/selection/`).

### CUT (`cut`)

**Implementation.** `methods/cut/implementation/train_ddp.py` (two processes,
`torchrun`) or `train.py` (one process). CUT mode with identity NCE, PatchNCE
over layers 0, 4, 8, 12, 16 with 256 patches and temperature 0.07, MLP feature
sampler, ResNet-9-block generator, PatchGAN discriminator, LSGAN loss. Tiled
H&E input (`HE2SPREPEAT`). Adam 2 × 10⁻⁴, β₁ 0.5, batch 8 per process,
100,000 iterations (constant for 50,000, then linear decay), last checkpoint.

## Dense regression

### Miphei-ViT (`miphei_vit`)

**Implementation.** `methods/miphei_vit/implementation/hepro/run_new_norm.py`
(training, `src/new_norm_train.py`), `sp_infer.py` (inference). H-Optimus-0
encoder adapted with LoRA and a ViTMatte-style decoder (`src/generators/mipheivit.py`),
tanh output on targets scaled to [−0.9, 0.9]. Loss: 50 × channel-weighted MSE
(weight of channel c proportional to 1/SD_c, minimum 1); no adversarial loss.
H&E normalized with the H-Optimus-0 statistics in training and inference.
Adam (β 0.5, 0.999), learning rate 2 × 10⁻⁴ × √batch with 400 warm-up steps,
constant to half of the run and then linear decay, gradient clipping 1, batch
16, 16-bit mixed precision, augmentation (crops, flips, coarse dropout,
brightness/contrast, blur, noise). Up to 100,000 steps with validation every
epoch, early stopping on the validation loss (patience 10), best validation
checkpoint.

### GigaTIME (`gigatime_original`) and GigaTIME-Reg (`gigatime_reg`)

`gigatime_original` is the published multi-label segmentation formulation: a
Nested U-Net predicting one probability map per marker from Otsu-binarized
targets (Dice and binary cross-entropy losses). The benchmark applies the
released checkpoint (23 outputs) without training
(`methods/gigatime/implementation/original/sp_infer_pretrain.py`; 256-pixel
input, ImageNet normalization, sigmoid probabilities × 255) and scores the
markers shared with each dataset.

`gigatime_reg` is the regression formulation used in the benchmark: the same
Nested U-Net architecture (`src/generators/gigatime.py`, upstream
`scripts/archs.py` with a tanh output) trained with the Miphei-ViT training
code on normalized intensities with the channel-weighted MSE loss, H&E
normalized with the dataset RGB statistics, learning rate 2 × 10⁻⁴ × √batch,
otherwise as Miphei-ViT.

## Context-aggregated regression

### ROSIE (`rosie`)

**Implementation.** `methods/rosie/implementation/train_he2sp.py` (training),
`sp_infer.py` (inference). ConvNeXt-Small (ImageNet initialization) regressing
the mean of the central 8 × 8 target pixels of a 128-pixel H&E window resized
to 224 pixels. Training samples random window centres inside each patch (16
per patch, 4 patches per batch), flips, ±10° rotation and color jitter; masked
MSE; Adam 10⁻⁴ with reduction on plateau of the validation R²; 100,000
iterations, best validation R². Inference slides the window at a stride of 8
pixels over the field of view (neighbouring patches provide the context), so
that every pixel receives a prediction; the sampling grid is aligned to pixel
centres.

### HEX (`hex`)

**Implementation.** `methods/hex/implementation/run.py` →
`hex/train_dist_sp_fds_paper_norm01.py` (training; model and FDS in
`hex/official_utils.py`), `infer_eval/infer_official.py` (inference),
`budget_train.py` (frozen-encoder continuation used for the two largest
cohorts), `cache_labels.py` (block-mean label cache). MUSK
(`musk_large_patch16_384`) encoder with marker-specific regression heads and the
upstream per-marker feature distribution smoothing (FDS: 50 bins, Gaussian
kernel size 9, σ 2, momentum 0.9; statistics from epoch 0, smoothing from
epoch 10, off from epoch 50 and always off at validation and inference).
Validation MSE is logged every 10 epochs. Higher-resolution setting: one value per 14 × 14-pixel block (mean of the
central 14 × 14 target pixels) from a 224-pixel window resized to 384 pixels.
Robust adaptive loss, Adam 10⁻⁵ with exponential decay 0.95 per epoch, batch 16,
120 epochs (the last four encoder layers and the heads for 100 epochs, then the
heads only for 20), final checkpoint. Inference slides the window at a stride
of 14 pixels.

## Pathology foundation models (`dpt_fm`)

**Implementation.** The Miphei-ViT training code with `+archs=dpt`
(`src/generators/dpt.py`, `dpt_blocks.py`). One of 15 frozen encoders
([`methods/pfm/specs.json`](../methods/pfm/specs.json),
[`configs/foundation_models/`](../configs/foundation_models)) with a DPT
decoder that fuses four intermediate feature maps (four stages for Swin) into a
dense prediction; only the decoder is trained, with the channel-weighted MSE
loss, learning rate 3 × 10⁻⁵ × √batch, batch 16, early stopping as Miphei-ViT.
Training normalizes H&E with ImageNet statistics (H-Optimus statistics for
H-Optimus-0 and H0-mini). The normalization at inference is set by
`inference_normalization`: `as_run` (default; the dataset RGB statistics, as in
the benchmark runs) or `training` (the training statistics).

MUSK is not one of the 15 encoders; it is part of HEX.

## Demo adapters

`configs/demo/` shortens training and reduces input sizes so that every method
runs on CPU on the synthetic fixture; `configs/crc_codex_demo/` runs the same
implementations on the CRC-CODEX demo. The YAML files under `configs/methods/`
select tiny adapters used only by `run_demo.sh`.
