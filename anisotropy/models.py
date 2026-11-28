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


class DinoV2B(torch.nn.Module):
    """Plain DINOv2 ViT-B/14: the backbone SALAD starts from, before any place-recognition training."""
    name = "dinov2b"

    def __init__(self):
        super().__init__()
        self.m = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14").eval()

    @torch.no_grad()
    def forward(self, x):
        out = self.m.forward_features(x)
        return {"cls": out["x_norm_clstoken"], "patches": out["x_norm_patchtokens"]}


class DINOv3(torch.nn.Module):
    """DINOv3 ViT-B/16, L/16, H+/16 or 7B/16 (LVD-1689M weights, the ungated timm mirrors). Runs at `res` = 256 px, so the
    patch grid is 16 x 16 like every other model here (extract.py reads `res`). Kept in fp32: its register tokens
    reach ~1,800x the patch norm (Experiment L), which would overflow fp16 inside LayerNorm. Returns, all after the
    final norm: `cls` [B,D], `patches` [B,256,D], `registers` [B,4,D], and `mid` [B,256,D] = the patch tokens of
    block 2/3 * depth (residual stream) passed through the final norm."""
    TIMM = {"dinov3b": "vit_base_patch16_dinov3.lvd1689m", "dinov3l": "vit_large_patch16_dinov3.lvd1689m",
            "dinov3h": "vit_huge_plus_patch16_dinov3.lvd1689m", "dinov3_7b": "vit_7b_patch16_dinov3.lvd1689m"}
    res = 256

    def __init__(self, name):
        super().__init__()
        self.name = name
        self.dtype = torch.bfloat16 if name == "dinov3_7b" else torch.float32
        self.bs = 16 if name == "dinov3_7b" else 64
        self.m = (self._load_bf16(self.TIMM[name]) if self.dtype == torch.bfloat16
                  else timm.create_model(self.TIMM[name], pretrained=True)).eval()
        self.npt = self.m.num_prefix_tokens  # 1 CLS + 4 registers
        self.mid_block = 2 * len(self.m.blocks) // 3 - 1  # 0-based: block 8 of 12, 16 of 24, 21 of 32, 26 of 40
        self._mid = None
        self.m.blocks[self.mid_block].register_forward_hook(lambda mod, inp, out: setattr(self, "_mid", out))

    @torch.no_grad()
    def forward(self, x):
        t = self.m.forward_features(x.to(self.dtype)).float()
        mid = self.m.norm(self._mid)[:, self.npt:].float()
        return {"cls": t[:, 0], "registers": t[:, 1:self.npt], "patches": t[:, self.npt:], "mid": mid}

    @staticmethod
    def _load_bf16(timm_name):
        """ViT-7B: 6.7B params are 27 GB in fp32, more than the free RAM or GPU, so build the model directly in
        bf16 (13.4 GB) and copy the fp32 checkpoint in tensor by tensor. bf16 has fp32's exponent range, so the
        high-norm registers do not overflow as they would in fp16."""
        from huggingface_hub import hf_hub_download
        from safetensors import safe_open
        prev = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        try:
            m = timm.create_model(timm_name, pretrained=False)
        finally:
            torch.set_default_dtype(prev)
        params = m.state_dict(keep_vars=True)
        path = hf_hub_download(f"timm/{timm_name}", "model.safetensors")
        with safe_open(path, framework="pt") as f:
            missing = set(params) - set(f.keys())
            assert not missing, missing
            for k in f.keys():
                params[k].data.copy_(f.get_tensor(k))
        return m


SALAD_REPO = Path(__file__).resolve().parent.parent / "third_party" / "salad"  # git clone serizba/salad (GPL-3)
SALAD_CKPT = "https://github.com/serizba/salad/releases/download/v1.0.0/dino_salad.ckpt"


class SALAD(torch.nn.Module):
    """SALAD (Izquierdo & Civera, CVPR 2024): DINOv2 ViT-B/14 with its last 4 blocks fine-tuned on GSV-Cities,
    plus an optimal-transport aggregator. The aggregator class is imported from the official repo, which is
    not vendored here; the backbone pass replicates its DINOv2 wrapper (all blocks, then the final norm).
    Returns `salad` [B,8448] = [256-d scene token | 64 clusters x 128] (L2-normalized), its two parts
    `salad_glob` / `salad_clu`, and the fine-tuned backbone's `cls` [B,768] and `patches` [B,256,768]."""
    name = "salad"

    def __init__(self):
        super().__init__()
        import importlib.util
        spec = importlib.util.spec_from_file_location("salad_agg", SALAD_REPO / "models/aggregators/salad.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self.m = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14")
        self.agg = mod.SALAD(num_channels=768, num_clusters=64, cluster_dim=128, token_dim=256)
        sd = torch.hub.load_state_dict_from_url(SALAD_CKPT, map_location="cpu")
        self.m.load_state_dict({k.removeprefix("backbone.model."): v for k, v in sd.items()
                                if k.startswith("backbone.model.")}, strict=True)
        self.agg.load_state_dict({k.removeprefix("aggregator."): v for k, v in sd.items()
                                  if k.startswith("aggregator.")}, strict=True)
        self.eval()

    @torch.no_grad()
    def forward(self, x):
        b, _, h, w = x.shape
        t = self.m.prepare_tokens_with_masks(x)
        for blk in self.m.blocks:
            t = blk(t)
        t = self.m.norm(t)
        cls, patches = t[:, 0], t[:, 1:]
        fmap = patches.reshape(b, h // 14, w // 14, -1).permute(0, 3, 1, 2)
        d = self.agg((fmap.float(), cls.float())).to(cls.dtype)  # Sinkhorn in fp32
        return {"cls": cls, "patches": patches, "salad": d, "salad_glob": d[:, :256], "salad_clu": d[:, 256:]}


MEGALOC_REPO = Path(__file__).resolve().parent.parent / "third_party" / "MegaLoc"  # git clone gmberton/MegaLoc (MIT)


class MegaLoc(torch.nn.Module):
    """MegaLoc (Berton & Masone, 2025): DINOv2 ViT-B/14 + a SALAD-style optimal-transport aggregator
    (64 clusters x 256 + 256-d token = 16,640-d), trained on several VPR datasets at once, then a learned
    linear layer to 8,448-d and L2 normalization. Model code is imported from the official repo (not vendored);
    weights from the Hugging Face repo gberton/MegaLoc. Returns `megaloc` [B,8448] (the published descriptor),
    `megaloc_pre` [B,16640] (the aggregator output before the linear layer), and the fine-tuned backbone's
    `cls` [B,768] and `patches` [B,256,768]."""
    name = "megaloc"

    def __init__(self):
        super().__init__()
        import importlib.util

        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file
        spec = importlib.util.spec_from_file_location("megaloc_model", MEGALOC_REPO / "megaloc_model.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self.m = mod.MegaLoc()
        self.m.load_state_dict(load_file(hf_hub_download("gberton/MegaLoc", "model.safetensors")), strict=True)
        self.eval()

    @torch.no_grad()
    def forward(self, x):
        fmap, cls = self.m.backbone(x)  # [B,768,H/14,W/14], [B,768]
        pre = self.m.aggregator.agg((fmap.float(), cls.float()))  # OT aggregation in fp32
        d = F.normalize(self.m.aggregator.linear(pre), dim=-1)
        return {"cls": cls, "patches": fmap.flatten(2).transpose(1, 2), "megaloc": d.to(cls.dtype),
                "megaloc_pre": pre.to(cls.dtype)}


def build(name):
    """dinov2g | dinov2b | dinov3b | dinov3l | salad | megaloc | ijepa | lejepa[_tag][_proj] | visreg[_tag][_proj]"""
    if name == "megaloc":
        m = MegaLoc().cuda().half()
        m.m.aggregator.float()  # aggregator + linear layer stay fp32
        return m
    if name.split("_")[0] in ("lejepa", "visreg"):
        return SSLViT(name).cuda().half()
    if name in DINOv3.TIMM:
        return DINOv3(name).cuda()  # fp32 (bf16 for 7B), see the class docstring
    if name == "salad":
        m = SALAD().cuda().half()
        m.agg.float()  # aggregator stays fp32
        return m
    return {"dinov2g": DinoV2G, "dinov2b": DinoV2B, "ijepa": IJEPA}[name]().cuda().half()


def global_descriptors(feats):
    """All global (image-level) descriptor variants we analyse, L2-normalized, float32."""
    out = {}
    if "cls" in feats:
        out["cls"] = feats["cls"].float()
    out["mean"] = feats["patches"].float().mean(1)
    out["gem"] = gem(feats["patches"])
    for k in ("salad", "salad_glob", "salad_clu", "megaloc", "megaloc_pre"):  # aggregator outputs from the model
        if k in feats:
            out[k] = feats[k].float()
    if "registers" in feats:  # DINOv3: mean register token, and CLS ⊕ mean (each half L2-normalized first)
        out["reg"] = feats["registers"].float().mean(1)
        out["cls_mean"] = torch.cat([F.normalize(out["cls"], dim=-1), F.normalize(out["mean"], dim=-1)], -1)
    return {k: F.normalize(v, dim=-1) for k, v in out.items()}
