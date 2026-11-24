# Upstream sources

HEPROBench's own code is released under the MIT license in [`LICENSE`](LICENSE).
The method implementations below are derived from the listed upstream
repositories; each upstream license file is kept next to the code it covers.

| Component | Directory | Upstream repository | Revision | Upstream license |
| --- | --- | --- | --- | --- |
| ROSIE | `methods/rosie/implementation/` | https://gitlab.com/enable-medicine-public/rosie | `0477e5f245a1416d8467377f04ce74df6e5aa192` | CC BY-NC 4.0 (`LICENSE`) |
| HEX | `methods/hex/implementation/` | https://github.com/lilab-stanford/HEX | `f5224d53f5922aac0b7f4c9d8a83802e9c93cfa9` (model and FDS); `83a8264883637ec894e08cb1e80b218db2b297ea` (dataset code) | — |
| CUT | `methods/cut/implementation/` | https://github.com/taesungp/contrastive-unpaired-translation | `b3ac297708dfb6f7589d04662277e53c0d579c27` | BSD-style (`LICENSE`) |
| Pix2Pix / CycleGAN | `methods/pytorch_cyclegan_and_pix2pix/implementation/` | https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix | `c3268edd50ec37a81600c9b981841f48929671b8` | BSD-style (`LICENSE`) |
| GigaTIME | `methods/gigatime/implementation/original/` | https://github.com/prov-gigatime/GigaTIME | `9240b5bac9114fc7dbc849cad741563e4d1b1a43` | Prov-GigaTIME License Terms (`LICENSE`) |
| HistoPlexer | `methods/histoplexer/implementation/` | https://github.com/ratschlab/HistoPlexer | `b378fc5ee764c231ab7c87064172a03afcb4678d` | CC BY-NC-ND 4.0 (`LICENSE`) |
| Miphei-ViT, GigaTIME-Reg, DPT-FM | `methods/miphei_vit/implementation/hepro/` | https://github.com/Sanofi-Public/MIPHEI-ViT | `2887b5f26fdf9a97f5c136ef4428d46a170045fd` | Sanofi non-commercial license (`LICENSE`) |

GigaTIME-Reg uses the GigaTIME network definition (`scripts/archs.py`) inside the
Miphei-ViT training code. DPT-FM uses the same training code with frozen
pathology foundation-model encoders.

## Dependencies installed separately

| Dependency | Used by | Source |
| --- | --- | --- |
| MUSK | HEX | https://github.com/lilab-stanford/MUSK |
| robust_loss_pytorch | HEX | https://github.com/jonbarron/robust_loss_pytorch |
| slidevips | Miphei-ViT data loading | https://github.com/Sanofi-Public/MIPHEI-ViT (`slidevips-python`) |
| Pathology foundation-model weights | DPT-FM, Miphei-ViT, clinical encoders | providers listed in [`methods/pfm/specs.json`](methods/pfm/specs.json) |

Pretrained weights are not stored in this repository.
