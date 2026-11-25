"""Feature extractors. Every model maps a normalized [B,3,224,224] batch to a dict of tensors.

dinov2g  : DINOv2 ViT-G/14. Returns `cls` [B,1536], final `patches` [B,256,1536] and the
           layer-31 value facet `value` [B,256,1536] (the AnyLoc descriptor, aggregated by VLAD later).
ijepa    : I-JEPA ViT-H/14 (IN-1k, target encoder). Returns `patches` [B,256,1280] (no CLS token).
lejepa,  : ViT-S/8 trained here from scratch with LeJEPA (SIGReg) / VISReg (anisotropy/ssl.py). The 224
visreg     input is resized to 128 px (its training size) -> the same 16x16 grid. Returns `cls` [B,384]
           and `patches` [B,256,384]. A suffix selects another checkpoint of the same method:
           "lejepa_ep300" loads weights/ssl_lejepa_ep300.pth. A "_proj" suffix ("visreg_proj") returns the
           128-d projector-head output (what SIGReg / VISReg regularize) as `cls` instead of the backbone CLS.
"""
from pathlib import Path

import timm
import torch
import torch.nn.functional as F

WEIGHTS = Path(__file__).resolve().parent.parent / "weights"
IJEPA_RAW = WEIGHTS / "IN1K-vit.h.14-300e.pth.tar"
IJEPA_ENC = WEIGHTS / "ijepa_vith14_target_encoder.pth"
ANYLOC_LAYER = 31  # AnyLoc: ViT-G/14, layer 31, value facet


def gem(patches, p=3.0, eps=1e-6):
    """GeM pooling over tokens: [B,N,D] -> [B,D]."""
    return patches.float().clamp(min=eps).pow(p).mean(1).pow(1.0 / p)


class DinoV2G(torch.nn.Module):
    name = "dinov2g"

    def __init__(self):
        super().__init__()
        self.m = torch.hub.load("facebookresearch/dinov2", "dinov2_vitg14").eval()
        self._qkv = None
        self.m.blocks[ANYLOC_LAYER].attn.qkv.register_forward_hook(
            lambda mod, inp, out: setattr(self, "_qkv", out))

    @torch.no_grad()
    def forward(self, x):
        out = self.m.forward_features(x)
        d = self.m.embed_dim
        value = self._qkv[:, 1:, 2 * d:]  # drop CLS token, keep V of [Q|K|V]
        return {"cls": out["x_norm_clstoken"], "patches": out["x_norm_patchtokens"], "value": value}


def strip_ijepa_checkpoint():
    """Keep only the target-encoder weights of the 10 GB official checkpoint, then delete it."""
    if IJEPA_ENC.exists():
        return
    ck = torch.load(IJEPA_RAW, map_location="cpu", weights_only=False, mmap=True)
    sd = {k.removeprefix("module."): v.clone() for k, v in ck["target_encoder"].items()}
    torch.save(sd, IJEPA_ENC)
    del ck
    IJEPA_RAW.unlink()


class IJEPA(torch.nn.Module):
    name = "ijepa"

    def __init__(self):
        super().__init__()
        strip_ijepa_checkpoint()
        self.m = timm.models.vision_transformer.VisionTransformer(
            img_size=224, patch_size=14, embed_dim=1280, depth=32, num_heads=16, mlp_ratio=4.0,
            class_token=False, global_pool="", num_classes=0)
        sd = torch.load(IJEPA_ENC, map_location="cpu")
        self.m.load_state_dict(sd, strict=True)
        self.m.eval()

    @torch.no_grad()
    def forward(self, x):
        return {"patches": self.m.forward_features(x)}


class SSLViT(torch.nn.Module):
    def __init__(self, name):
        super().__init__()
        from anisotropy.ssl import GLOBAL, Net
        self.name, self.res = name, GLOBAL
        net = Net()
        net.load_state_dict(torch.load(WEIGHTS / f"ssl_{name.removesuffix('_proj')}.pth", map_location="cpu")["net"],
                            strict=True)
        self.m = net.backbone.eval()
        self.proj = net.proj.eval() if name.endswith("_proj") else None

    @torch.no_grad()
    def forward(self, x):
        x = F.interpolate(x.float(), size=(self.res, self.res), mode="bilinear", antialias=True).to(x.dtype)
        t = self.m.forward_features(x)
        cls = t[:, 0] if self.proj is None else self.proj(t[:, 0])
        return {"cls": cls, "patches": t[:, 1:]}


def build(name):
    """dinov2g | ijepa | lejepa[_tag][_proj] | visreg[_tag][_proj]"""
    if name.split("_")[0] in ("lejepa", "visreg"):
        return SSLViT(name).cuda().half()
    return {"dinov2g": DinoV2G, "ijepa": IJEPA}[name]().cuda().half()


def global_descriptors(feats):
    """All global (image-level) descriptor variants we analyse, L2-normalized, float32."""
    out = {}
    if "cls" in feats:
        out["cls"] = feats["cls"].float()
    out["mean"] = feats["patches"].float().mean(1)
    out["gem"] = gem(feats["patches"])
    return {k: F.normalize(v, dim=-1) for k, v in out.items()}
