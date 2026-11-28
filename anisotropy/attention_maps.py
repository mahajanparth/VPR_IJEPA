"""CLS-token attention maps for matched database / query pairs.

For each dataset, two pairs (anisotropy.megaloc_layers.pick_pair with seeds 0 and 1: a random query with a true
match and its nearest database image; Eynsham uses camera 0 only, so both images face forward). For every
model and layer below, the attention of the CLS token to the 256 patches, averaged over heads, is recomputed
from that block's own q and k (softmax(q k^T / sqrt(d)), the same as the block computes):
  DINOv2-G layer 31 (AnyLoc's layer), DINOv2-G final layer (40), DINOv2-B final layer (12), MegaLoc final layer (12).
Images are decoded on the CPU and resized exactly as everywhere else (extract.preprocess, 224 px).

Writes results/figures/K_attention_{dataset}.png and results/attention_maps.json (per map: the share of attention
on the single most-attended patch, a measure of "attention sink" artifact tokens, and the normalized entropy).
Run: python -m anisotropy.attention_maps
"""
import json

import matplotlib
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.io import ImageReadMode, decode_jpeg, read_file

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from anisotropy.data import load_dataset  # noqa: E402
from anisotropy.extract import preprocess  # noqa: E402
from anisotropy.megaloc_layers import pick_pair, raw_image  # noqa: E402
from anisotropy.models import ANYLOC_LAYER, build  # noqa: E402
from anisotropy.rotation import RES_DIR  # noqa: E402

DATASETS = ["st_lucia", "nordland", "eynsham"]
TITLES = {"st_lucia": "St Lucia", "nordland": "Nordland", "eynsham": "Eynsham"}
SEEDS = (0, 1)
# column label, model name, block index (-1 = last)
MAPS = [("DINOv2-G · layer 31", "dinov2g", ANYLOC_LAYER), ("DINOv2-G · layer 40 (final)", "dinov2g", -1),
        ("DINOv2-B · layer 12 (final)", "dinov2b", -1), ("MegaLoc · layer 12 (final)", "megaloc", -1)]


def blocks_of(model):
    for name, mod in model.named_modules():
        if name.endswith("blocks") and isinstance(mod, torch.nn.ModuleList):
            return mod
    raise RuntimeError("no transformer blocks found")


def load(path):
    img = decode_jpeg(read_file(path), mode=ImageReadMode.RGB)  # CPU decode
    return preprocess([img.cuda()])


@torch.no_grad()
def cls_attention(model, block, x):
    """CLS -> patch attention [256] (head-averaged) of one block, recomputed from its q and k."""
    attn = block.attn
    box = {}
    h = attn.register_forward_pre_hook(lambda m, args: box.update(x=args[0]))
    try:
        model(x)
    finally:
        h.remove()
    t = box["x"].float()
    b, n, c = t.shape
    qkv = F.linear(t, attn.qkv.weight.float(), None if attn.qkv.bias is None else attn.qkv.bias.float())
    qkv = qkv.reshape(b, n, 3, attn.num_heads, c // attn.num_heads).permute(2, 0, 3, 1, 4)
    a = torch.softmax(qkv[0] @ qkv[1].transpose(-2, -1) * attn.scale, dim=-1)  # [B,H,N,N]
    return a[0, :, 0, 1:].mean(0)  # drop register-free CLS self-attention, average heads


def stats(a):
    p = (a / a.sum()).clamp(min=1e-12)
    return {"max_share": float(p.max()), "entropy_norm": float(-(p * p.log()).sum() / np.log(len(p)))}


def main():
    pairs = {d: [] for d in DATASETS}
    for d in DATASETS:
        ds = load_dataset(d)
        for s in SEEDS:
            di, qi, dist = pick_pair(ds, seed=s)
            pairs[d].append({"db": ds.db.paths[di], "q": ds.q.paths[qi], "dist_m": dist})
    maps = {}  # (d, pair, role, col) -> [16,16]
    out = {}
    for col, (label, mname, bi) in enumerate(MAPS):
        if col == 0 or MAPS[col - 1][1] != mname:
            model = build(mname)
            blocks = blocks_of(model)
        for d in DATASETS:
            for pi, pr in enumerate(pairs[d]):
                for role in ("db", "q"):
                    a = cls_attention(model, blocks[bi], load(pr[role]))
                    maps[(d, pi, role, col)] = a.reshape(16, 16).cpu().numpy()
                    out.setdefault(d, {}).setdefault(f"pair{pi}_{role}", {})[label] = stats(a)
        if col == len(MAPS) - 1 or MAPS[col + 1][1] != mname:
            del model, blocks
            torch.cuda.empty_cache()
    fig_dir = RES_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    for d in DATASETS:
        rows = [(pi, role) for pi in range(len(SEEDS)) for role in ("db", "q")]
        fig, axs = plt.subplots(len(rows), 1 + len(MAPS), figsize=(2.3 * (1 + len(MAPS)), 2.35 * len(rows)))
        for r, (pi, role) in enumerate(rows):
            img = raw_image(pairs[d][pi][role])
            axs[r, 0].imshow(img)
            name = {"db": "database", "q": "query"}[role]
            if d == "nordland":
                name += " (summer)" if role == "db" else " (winter)"
            axs[r, 0].set_ylabel(f"pair {pi + 1} · {name}" + (f"\n{pairs[d][pi]['dist_m']:.1f} m apart" if role == "q" else ""),
                                 fontsize=8.5)
            for c in range(len(MAPS)):
                a = maps[(d, pi, role, c)]
                up = F.interpolate(torch.from_numpy(a)[None, None], size=(224, 224), mode="bilinear", align_corners=False)[0, 0].numpy()
                vmax = np.percentile(a, 99)  # cap single sink tokens so the rest of the map stays visible
                axs[r, c + 1].imshow(img)
                axs[r, c + 1].imshow(up, cmap="inferno", alpha=0.62, vmin=0, vmax=vmax)
                st = out[d][f"pair{pi}_{role}"][MAPS[c][0]]
                axs[r, c + 1].text(3, 220, f"top patch {100 * st['max_share']:.0f}%", color="white", fontsize=7,
                                   bbox={"facecolor": "black", "alpha": 0.55, "pad": 1.5, "edgecolor": "none"})
                if r == 0:
                    axs[r, c + 1].set_title(MAPS[c][0], fontsize=9)
        axs[0, 0].set_title("image", fontsize=9)
        for ax in axs.ravel():
            ax.set_xticks([]); ax.set_yticks([])
        fig.suptitle(f"{TITLES[d]}: CLS-token attention to the patches, averaged over heads (database / query pairs)",
                     x=0.01, ha="left", fontsize=11)
        fig.tight_layout()
        fig.savefig(fig_dir / f"K_attention_{d}.png", dpi=130, facecolor="#fcfcfb")
        plt.close(fig)
        print("wrote", fig_dir / f"K_attention_{d}.png")
    (RES_DIR / "attention_maps.json").write_text(json.dumps({"pairs": pairs, "stats": out}, indent=1))


if __name__ == "__main__":
    main()
