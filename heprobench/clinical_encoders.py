"""Frozen encoders for the clinical models.

H&E patch encoders (``features.he_extractor.name``): ``conch_v1``, ``uni2``,
``resnet18_ssl`` (self-supervised histology ResNet18 of Ciga et al., checkpoint
``tenpercent_resnet18.ckpt``) and ``resnet18_imagenet`` (torchvision weights).

Virtual-marker encoders (``features.extractor.name``): ``dinov2_vits14`` (one
channel replicated to three, ImageNet normalization; see
``clinical_features.py``), ``kronos`` and ``virtues``.

KRONOS: all channels at once, input ``uint8 / 255`` resized to 224 pixels and
normalized with the per-marker mean and SD of the KRONOS marker metadata;
the patch feature is the class token and the channel features are the mean
marker patch tokens (384 dimensions).

VIRTUES (``virtues-sp32``): protein channels only (the nuclear channel is
excluded), area-downsampled from 256 to 128 pixels and z-scored per slide and
channel on the generated ``uint8`` intensities; the patch feature is the mean
of the patch summary tokens and the channel features are the mean spatial
marker tokens (512 dimensions). Each channel is identified by the ESM-2 protein
embedding of its UniProt entry (Pan-CK: mean of KRT8 and KRT18).

The external packages (``conch``, ``timm``, ``kronos``, ``virtues``) and the
gated weights are installed and requested separately.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

KRONOS_ALIASES = {"CD8A": "CD8", "PD-L1": "PDL1", "PD-1": "PD1", "PANCK": "CYTOKERATIN"}
VIRTUES_UNIPROT = {
    "CD8A": "P01732", "PD-L1": "Q9NZQ7", "CD66B": "P31997", "CD163": "Q86VB7", "CD68": "P34810",
    "CD3": "P07766", "PD-1": "Q15116", "FOXP3": "Q9BZS1", "CD20": "P11836", "PANCK": "PANCK",
}
VIRTUES_NUCLEAR = {"DAPI"}


# ----------------------------------------------------------------------------- H&E encoders


def _resnet18(state_dict: dict[str, torch.Tensor]) -> torch.nn.Module:
    import torchvision

    model = torchvision.models.resnet18(weights=None)
    result = model.load_state_dict(state_dict, strict=False)
    if result.unexpected_keys or not set(result.missing_keys) <= {"fc.weight", "fc.bias"}:
        raise ValueError(f"Unexpected ResNet18 checkpoint keys: {result}")
    model.fc = torch.nn.Identity()
    return model


def load_he_encoder(cfg: dict[str, Any], device: torch.device) -> tuple[torch.nn.Module, Callable[[np.ndarray], torch.Tensor], int]:
    """Return (model, preprocessing of an RGB uint8 patch, feature dimension)."""
    from PIL import Image

    name = str(cfg["name"]).lower()

    def imagenet(size: int, resample=Image.BICUBIC):
        mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
        std = torch.tensor(IMAGENET_STD).view(3, 1, 1)

        def transform(rgb: np.ndarray) -> torch.Tensor:
            image = Image.fromarray(rgb).convert("RGB").resize((size, size), resample)
            return (torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1).float() / 255 - mean) / std

        return transform

    if name in {"resnet18_ssl", "resnet18_imagenet"}:
        checkpoint = torch.load(cfg["checkpoint"], map_location="cpu", weights_only=False)
        if name == "resnet18_ssl":
            # Lightning checkpoint with keys 'model.resnet.*'; the projection head is not part of the encoder.
            state = {k.replace("model.", "").replace("resnet.", ""): v for k, v in checkpoint["state_dict"].items()}
        else:
            state = checkpoint
        state = {k: v for k, v in state.items() if not k.startswith("fc.")}
        return _resnet18(state).eval().to(device), imagenet(224), 512
    if name == "conch_v1":
        from conch.open_clip_custom import create_model_from_pretrained

        model, preprocess = create_model_from_pretrained("conch_ViT-B-16", cfg.get("checkpoint", "hf_hub:MahmoodLab/conch"))
        model = model.eval().to(device)

        class _Conch(torch.nn.Module):
            def __init__(self, inner):
                super().__init__()
                self.inner = inner

            def forward(self, x):
                return self.inner.encode_image(x, proj_contrast=False, normalize=False)

        return _Conch(model), lambda rgb: preprocess(Image.fromarray(rgb).convert("RGB")), 512
    if name == "uni2":
        import timm

        kwargs = {
            "img_size": 224, "patch_size": 14, "depth": 24, "num_heads": 24, "init_values": 1e-5, "embed_dim": 1536,
            "mlp_ratio": 2.66667 * 2, "num_classes": 0, "no_embed_class": True, "mlp_layer": timm.layers.SwiGLUPacked,
            "act_layer": torch.nn.SiLU, "reg_tokens": 8, "dynamic_img_size": True,
        }
        model = timm.create_model(cfg.get("checkpoint", "hf-hub:MahmoodLab/UNI2-h"), pretrained=True, **kwargs)
        return model.eval().to(device), imagenet(224), 1536
    raise ValueError(f"Unknown H&E encoder {name!r}; expected conch_v1, uni2, resnet18_ssl or resnet18_imagenet")


def encode_he_patches(model: torch.nn.Module, transform: Callable, patches: Sequence[np.ndarray], device: torch.device, batch_size: int = 128) -> np.ndarray:
    out = []
    with torch.inference_mode():
        for start in range(0, len(patches), batch_size):
            x = torch.stack([transform(p) for p in patches[start:start + batch_size]]).to(device)
            out.append(model(x).float().cpu().numpy())
    return np.concatenate(out, axis=0)


# ----------------------------------------------------------------------------- virtual-marker encoders


def kronos_features(pred: Any, channel_names: Sequence[str], device: torch.device, batch_size: int = 2, checkpoint: str = "hf_hub:MahmoodLab/kronos"):
    """KRONOS features of one slide; ``pred`` is (patches, H, W, channels) uint8. Returns (patch, channel) features."""
    import csv

    from huggingface_hub import hf_hub_download
    from kronos import create_model_from_pretrained

    with open(hf_hub_download("MahmoodLab/kronos", "marker_metadata.csv")) as handle:
        meta = {r["marker_name"]: r for r in csv.DictReader(handle)}
    mapped = [KRONOS_ALIASES.get(n, n) for n in channel_names]
    missing = [m for m in mapped if m not in meta]
    if missing:
        raise ValueError(f"Markers unknown to KRONOS: {missing}")
    marker_ids = torch.tensor([[int(meta[m]["marker_id"]) for m in mapped]], device=device)
    mean = torch.tensor([float(meta[m]["marker_mean"]) for m in mapped], device=device)[None, :, None, None]
    std = torch.tensor([float(meta[m]["marker_std"]) for m in mapped], device=device)[None, :, None, None]
    model, _, dim = create_model_from_pretrained(checkpoint_path=checkpoint)
    model = model.eval().to(device)
    patches, markers = [], []
    with torch.inference_mode():
        for start in range(0, pred.shape[0], batch_size):
            x = torch.from_numpy(np.asarray(pred[start:start + batch_size])).to(device).float().permute(0, 3, 1, 2) / 255.0
            if x.shape[-2:] != (224, 224):
                x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
            patch, marker, _ = model((x - mean) / std, marker_ids=marker_ids.repeat(x.shape[0], 1))
            patches.append(patch.float().cpu())
            markers.append(marker.float().cpu())
    return torch.cat(patches).numpy(), torch.cat(markers).numpy()


def _slide_channel_moments(pred: Any, indices: Sequence[int], chunk: int = 32) -> tuple[np.ndarray, np.ndarray]:
    """Mean and SD of each uint8 channel over all pixels of the slide's patches."""
    hist = np.zeros((len(indices), 256), dtype=np.int64)
    for start in range(0, len(pred), chunk):
        x = np.asarray(pred[start:start + chunk])
        if x.dtype != np.uint8:
            raise ValueError(f"Expected uint8 virtual images, got {x.dtype}")
        for c, i in enumerate(indices):
            hist[c] += np.bincount(x[..., i].ravel(), minlength=256)
    values = np.arange(256, dtype=np.float64)[None, :]
    total = hist.sum(1)
    mean = (hist * values).sum(1) / total
    variance = (hist * (values - mean[:, None]) ** 2).sum(1) / total
    return mean, np.sqrt(np.maximum(variance, 1e-8))


def virtues_features(pred: Any, channel_names: Sequence[str], embeddings_dir: str | Path, device: torch.device, batch_size: int = 2,
                     weights: tuple[str, str] = ("bunnelab/virtues", "virtues-sp32/model.safetensors")):
    """VIRTUES features of one slide. Returns (patch, channel) features and the channel names used."""
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    from virtues.modules.multiplex_virtues import MultiplexVirtues
    from virtues.utils.utils import load_marker_embedding_dict, load_marker_embeddings

    embeddings = load_marker_embeddings(str(embeddings_dir))
    embedding_index = load_marker_embedding_dict(str(embeddings_dir))
    model = MultiplexVirtues(prior_bias_embeddings=embeddings)
    model.load_state_dict(load_file(hf_hub_download(*weights)), strict=True)
    model = model.eval().to(device)
    indices = [i for i, n in enumerate(channel_names) if n not in VIRTUES_NUCLEAR]
    names = [channel_names[i] for i in indices]
    unknown = [n for n in names if n not in VIRTUES_UNIPROT]
    if unknown:
        raise ValueError(f"No protein embedding configured for {unknown}")
    channel_ids = torch.tensor([embedding_index[VIRTUES_UNIPROT[n]] for n in names], device=device)
    mean, std = _slide_channel_moments(pred, indices)
    mean_t = torch.tensor(mean, device=device, dtype=torch.float32).view(-1, 1, 1)
    std_t = torch.tensor(std, device=device, dtype=torch.float32).view(-1, 1, 1)
    patches, markers = [], []
    for start in range(0, pred.shape[0], batch_size):
        x = torch.from_numpy(np.asarray(pred[start:start + batch_size])[..., indices]).to(device).float().permute(0, 3, 1, 2)
        x = (F.interpolate(x, size=(128, 128), mode="area") - mean_t) / std_t
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            encoded = model.encoder.forward_list([tile for tile in x], [channel_ids for _ in range(len(x))])
        patches.append(torch.stack([t.float().mean((0, 1)).cpu() for t in encoded.patch_summary_tokens]))
        markers.append(torch.stack([t.float().mean((1, 2)).cpu() for t in encoded.encoded_multiplex]))
    return torch.cat(patches).numpy(), torch.cat(markers).numpy(), names


def prepare_virtues_embeddings(esm_dir: str | Path, out_dir: str | Path) -> None:
    """Panel embeddings for VIRTUES from ESM-2 (esm2_t30_150M_UR50D) protein embeddings ``<UniProt>.pt``.

    Pan-CK is the mean of KRT8 (P05787) and KRT18 (P05783); the nuclear channel gets a zero vector.
    """
    esm_dir, out_dir = Path(esm_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for uniprot in sorted(set(VIRTUES_UNIPROT.values()) - {"PANCK"}):
        torch.save(torch.load(esm_dir / f"{uniprot}.pt", weights_only=True), out_dir / f"{uniprot}.pt")
    keratins = [torch.load(esm_dir / f"{u}.pt", weights_only=True) for u in ("P05787", "P05783")]
    torch.save(torch.stack(keratins).mean(0), out_dir / "PANCK.pt")
    torch.save(torch.zeros_like(keratins[0]), out_dir / "DAPI.pt")
