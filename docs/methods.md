# Methods

Each method keeps its own implementation under `methods/<dir>/implementation/`
(upstream sources in [UPSTREAM.md](../UPSTREAM.md)) and has a runner that
translates the experiment JSON into the method's own command. The registry is
[`methods/registry.json`](../methods/registry.json); the benchmark settings are
in [`configs/experiments/`](../configs/experiments) and, for DPT-FM, in
[`configs/foundation_models/`](../configs/foundation_models) (one file per
encoder).

| Method | Name | Directory |
| --- | --- | --- |
| Pix2Pix | `pix2pix` | `methods/pytorch_cyclegan_and_pix2pix/` |
| HistoPlexer | `histoplexer` | `methods/histoplexer/` |
| CycleGAN | `cyclegan` | `methods/pytorch_cyclegan_and_pix2pix/` |
| CUT | `cut` | `methods/cut/` |
| Miphei-ViT | `miphei_vit` | `methods/miphei_vit/` |
| GigaTIME (released model) | `gigatime_original` | `methods/gigatime/` |
| GigaTIME-Reg | `gigatime_reg` | `methods/gigatime/` |
| ROSIE | `rosie` | `methods/rosie/` |
| HEX | `hex` | `methods/hex/` |
| DPT-FM | `dpt_fm` | `methods/dpt_fm/` |

`python -m heprobench list-methods` and `python -m heprobench list-encoders`
list the registered methods and the 15 foundation-model encoders.

## Changes to the upstream code

- **HistoPlexer.** In the upstream implementation the patch-wise contrastive
  loss passes no gradient to the generator: the VGG features of the generated
  image are computed inside `torch.no_grad()`, and the per-channel losses are
  combined with `torch.tensor(...)`. Here the features of the generated image
  keep the autograd graph and the losses are combined with `torch.stack`
  (`methods/histoplexer/implementation/src/trainers/histoplexer_trainer.py`,
  `_get_asp_loss`). The inference weights are chosen on the validation set
  (`select_inference_weights.py`).
- **GigaTIME.** `gigatime_original` applies the released checkpoint without
  training (`methods/gigatime/implementation/original/sp_infer_pretrain.py`).
  `gigatime_reg` keeps the Nested U-Net architecture and trains it as a
  regression model with the Miphei-ViT training code
  (`methods/miphei_vit/implementation/hepro/src/generators/gigatime.py`).
- **DPT-FM.** A frozen encoder with a DPT decoder, trained with the Miphei-ViT
  training code (`methods/miphei_vit/implementation/hepro/src/generators/dpt.py`).
